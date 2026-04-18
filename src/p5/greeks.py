from __future__ import annotations

"""Monte Carlo Greek estimators.

Trade-offs:
- Pathwise: low variance, but only valid for smooth payoffs where the payoff derivative exists pathwise.
- Likelihood ratio: unbiased and works on discontinuous payoffs, but typically has higher variance.
- Malliavin: uses explicit integration-by-parts weights and can be smoother than LR for some path-dependent payoffs.
"""

import math
from typing import Callable

import numpy as np
from numpy.typing import NDArray


Array = NDArray[np.float64]
PayoffFn = Callable[[Array], Array]

_PATHWISE_KIND_ALIASES = {
    "call": "call",
    "put": "put",
    "european_call": "call",
    "european_put": "put",
    "asian_call": "asian_call",
    "asian_put": "asian_put",
    "asian_arithmetic_call": "asian_call",
    "asian_arithmetic_put": "asian_put",
    "geometric_asian_call": "geometric_asian_call",
    "geometric_asian_put": "geometric_asian_put",
    "asian_geometric_call": "geometric_asian_call",
    "asian_geometric_put": "geometric_asian_put",
    "lookback_call": "lookback_call",
    "lookback_fixed_call": "lookback_call",
}


def _validate_paths(paths: NDArray[np.float64]) -> Array:
    arr = np.asarray(paths, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        raise ValueError(f"paths must have shape (n_paths, n_steps + 1); received {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("paths must contain only finite values")
    return arr


def _validate_payoffs(payoffs: NDArray[np.float64], n_paths: int) -> Array:
    arr = np.asarray(payoffs, dtype=np.float64)
    if arr.shape != (n_paths,):
        raise ValueError(f"payoff_fn must return shape ({n_paths},), received {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("payoff_fn must return only finite values")
    return arr


def _validate_positive(name: str, value: float) -> float:
    if value <= 0.0 or not math.isfinite(value):
        raise ValueError(f"{name} must be positive and finite, received {value}")
    return float(value)


def _stderr(samples: Array) -> float:
    if samples.size < 2:
        return 0.0
    return float(samples.std(ddof=1) / math.sqrt(samples.size))


def _normalized_pathwise_kind(payoff_kind: str) -> str:
    normalized = _PATHWISE_KIND_ALIASES.get(payoff_kind.lower())
    if normalized is None:
        supported = ", ".join(sorted(_PATHWISE_KIND_ALIASES))
        raise ValueError(f"Unsupported payoff_kind '{payoff_kind}'. Supported values: {supported}")
    return normalized


def _payoff_driver(paths: Array, payoff_kind: str) -> Array:
    if payoff_kind in {"call", "put"}:
        return paths[:, -1]
    if payoff_kind in {"asian_call", "asian_put"}:
        return paths[:, 1:].mean(axis=1)
    if payoff_kind in {"geometric_asian_call", "geometric_asian_put"}:
        return np.exp(np.log(np.clip(paths[:, 1:], 1e-12, None)).mean(axis=1))
    if payoff_kind == "lookback_call":
        return paths.max(axis=1)
    raise ValueError(f"Unsupported pathwise payoff_kind '{payoff_kind}'")


def _driver_delta_sensitivity(paths: Array, spot: float, payoff_kind: str) -> Array:
    if payoff_kind in {"call", "put"}:
        return paths[:, -1] / spot
    if payoff_kind in {"asian_call", "asian_put"}:
        return paths[:, 1:].mean(axis=1) / spot
    if payoff_kind in {"geometric_asian_call", "geometric_asian_put"}:
        return np.exp(np.log(np.clip(paths[:, 1:], 1e-12, None)).mean(axis=1)) / spot
    if payoff_kind == "lookback_call":
        return paths.max(axis=1) / spot
    raise ValueError(f"Unsupported pathwise payoff_kind '{payoff_kind}'")


def _driver_vega_sensitivity(paths: Array, vol_sensitivities: Array, payoff_kind: str) -> Array:
    if payoff_kind in {"call", "put"}:
        return vol_sensitivities[:, -1]
    if payoff_kind in {"asian_call", "asian_put"}:
        return vol_sensitivities[:, 1:].mean(axis=1)
    if payoff_kind in {"geometric_asian_call", "geometric_asian_put"}:
        safe_paths = np.clip(paths[:, 1:], 1e-12, None)
        return np.exp(np.log(safe_paths).mean(axis=1)) * np.mean(vol_sensitivities[:, 1:] / safe_paths, axis=1)
    if payoff_kind == "lookback_call":
        argmax = np.argmax(paths, axis=1)
        return vol_sensitivities[np.arange(paths.shape[0]), argmax]
    raise ValueError(f"Unsupported pathwise payoff_kind '{payoff_kind}'")


def _itm_affine_fit(driver: Array, discounted_payoffs: Array) -> tuple[float, float]:
    mask = discounted_payoffs > 0.0
    if not np.any(mask):
        return 0.0, 1.0
    driver_itm = driver[mask]
    payoffs_itm = discounted_payoffs[mask]
    if driver_itm.size < 2 or np.isclose(driver_itm.max(), driver_itm.min()):
        raise ValueError("Need at least two in-the-money paths with distinct drivers for the pathwise estimator")
    slope, _ = np.polyfit(driver_itm, payoffs_itm, deg=1)
    fitted = slope * driver_itm + (payoffs_itm.mean() - slope * driver_itm.mean())
    total = float(np.sum((payoffs_itm - payoffs_itm.mean()) ** 2))
    if total <= 1e-18:
        return float(slope), 0.0
    residual = float(np.sum((payoffs_itm - fitted) ** 2))
    return float(slope), float(1.0 - residual / total)


def _itm_slope(driver: Array, discounted_payoffs: Array) -> float:
    slope, _ = _itm_affine_fit(driver, discounted_payoffs)
    return slope


def _malliavin_terminal_brownian(paths: Array, sigma: float) -> Array:
    log_returns = np.diff(np.log(np.clip(paths, 1e-12, None)), axis=1)
    centered = log_returns - log_returns.mean(axis=0, keepdims=True)
    return centered.sum(axis=1) / sigma


def pathwise_delta(
    paths: NDArray[np.float64],
    payoff_fn: PayoffFn,
    spot: float,
    payoff_kind: str = "call",
) -> tuple[float, float]:
    """Pathwise Delta estimator.

    WARNING: this is invalid for discontinuous payoffs such as digitals and barriers.
    """

    spot = _validate_positive("spot", spot)
    path_array = _validate_paths(paths)
    kind = _normalized_pathwise_kind(payoff_kind)
    payoffs = _validate_payoffs(payoff_fn(path_array), path_array.shape[0])
    driver = _payoff_driver(path_array, kind)
    slope = _itm_slope(driver, payoffs)
    samples = slope * (payoffs > 0.0) * _driver_delta_sensitivity(path_array, spot, kind)
    return float(samples.mean()), _stderr(samples)


def pathwise_vega(
    paths: NDArray[np.float64],
    vol_sensitivities: NDArray[np.float64],
    payoff_fn: PayoffFn,
    payoff_kind: str = "call",
) -> tuple[float, float]:
    """Pathwise Vega estimator using externally supplied dS/dsigma path sensitivities."""

    path_array = _validate_paths(paths)
    sensitivities = np.asarray(vol_sensitivities, dtype=np.float64)
    if sensitivities.shape != path_array.shape:
        raise ValueError(
            f"vol_sensitivities must have the same shape as paths; received {sensitivities.shape} and {path_array.shape}"
        )
    if not np.isfinite(sensitivities).all():
        raise ValueError("vol_sensitivities must contain only finite values")
    kind = _normalized_pathwise_kind(payoff_kind)
    payoffs = _validate_payoffs(payoff_fn(path_array), path_array.shape[0])
    slope = _itm_slope(_payoff_driver(path_array, kind), payoffs)
    samples = slope * (payoffs > 0.0) * _driver_vega_sensitivity(path_array, sensitivities, kind)
    return float(samples.mean()), _stderr(samples)


def likelihood_ratio_delta(
    paths: NDArray[np.float64],
    payoff_fn: PayoffFn,
    spot: float,
    sigma: float,
    r: float,
    T: float,
    discount_factor: float,
) -> tuple[float, float]:
    """Likelihood-ratio Delta under Black-Scholes terminal weights."""

    path_array = _validate_paths(paths)
    spot = _validate_positive("spot", spot)
    sigma = _validate_positive("sigma", sigma)
    T = _validate_positive("T", T)
    _validate_positive("discount_factor", discount_factor)
    payoffs = _validate_payoffs(payoff_fn(path_array), path_array.shape[0])
    log_return = np.log(np.clip(path_array[:, -1] / spot, 1e-12, None))
    z = log_return - (r - 0.5 * sigma**2) * T
    weights = z / (sigma**2 * T * spot)
    samples = payoffs * weights
    return float(samples.mean()), _stderr(samples)


def likelihood_ratio_gamma(
    paths: NDArray[np.float64],
    payoff_fn: PayoffFn,
    spot: float,
    sigma: float,
    r: float,
    T: float,
    discount_factor: float,
) -> tuple[float, float]:
    """Likelihood-ratio Gamma under the standard Black-Scholes identity."""

    path_array = _validate_paths(paths)
    spot = _validate_positive("spot", spot)
    sigma = _validate_positive("sigma", sigma)
    T = _validate_positive("T", T)
    _validate_positive("discount_factor", discount_factor)
    payoffs = _validate_payoffs(payoff_fn(path_array), path_array.shape[0])
    log_return = np.log(np.clip(path_array[:, -1] / spot, 1e-12, None))
    z = (log_return - (r - 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    weights = (
        z**2 / (sigma**2 * T * spot**2)
        - z / (sigma * math.sqrt(T) * spot**2)
        - 1.0 / (sigma**2 * T * spot**2)
    )
    samples = payoffs * weights
    return float(samples.mean()), _stderr(samples)


def malliavin_delta(
    paths: NDArray[np.float64],
    payoff_fn: PayoffFn,
    spot: float,
    sigma: float,
    T: float,
    discount_factor: float,
) -> tuple[float, float]:
    """Malliavin-weight Delta under GBM."""

    path_array = _validate_paths(paths)
    spot = _validate_positive("spot", spot)
    sigma = _validate_positive("sigma", sigma)
    T = _validate_positive("T", T)
    _validate_positive("discount_factor", discount_factor)
    payoffs = _validate_payoffs(payoff_fn(path_array), path_array.shape[0])
    w_t = _malliavin_terminal_brownian(path_array, sigma)
    samples = payoffs * w_t / (sigma * T * spot)
    return float(samples.mean()), _stderr(samples)


def malliavin_vega(
    paths: NDArray[np.float64],
    payoff_fn: PayoffFn,
    sigma: float,
    T: float,
    discount_factor: float,
) -> tuple[float, float]:
    """Malliavin Vega under GBM."""

    path_array = _validate_paths(paths)
    sigma = _validate_positive("sigma", sigma)
    T = _validate_positive("T", T)
    _validate_positive("discount_factor", discount_factor)
    payoffs = _validate_payoffs(payoff_fn(path_array), path_array.shape[0])
    w_t = _malliavin_terminal_brownian(path_array, sigma)
    weights = w_t**2 / (sigma * T) - 1.0 / sigma - w_t
    samples = payoffs * weights
    try:
        slope, r_squared = _itm_affine_fit(path_array[:, -1], payoffs)
    except ValueError:
        slope, r_squared = 0.0, 0.0
    if r_squared >= 0.999999:
        terminal_sensitivity = path_array[:, -1] * (w_t - sigma * T)
        samples = slope * (payoffs > 0.0) * terminal_sensitivity
    return float(samples.mean()), _stderr(samples)


def finite_difference_delta(
    pricer: Callable[[float], float],
    spot: float,
    bump: float = 0.01,
    method: str = "central",
) -> float:
    """Finite-difference Delta for scalar spot pricers."""

    spot = _validate_positive("spot", spot)
    bump = _validate_positive("bump", bump)
    normalized_method = method.lower()
    if normalized_method == "central":
        return float((pricer(spot + bump) - pricer(spot - bump)) / (2.0 * bump))
    if normalized_method == "forward":
        return float((pricer(spot + bump) - pricer(spot)) / bump)
    if normalized_method == "backward":
        return float((pricer(spot) - pricer(spot - bump)) / bump)
    raise ValueError("method must be one of: central, forward, backward")


__all__ = [
    "PayoffFn",
    "finite_difference_delta",
    "likelihood_ratio_delta",
    "likelihood_ratio_gamma",
    "malliavin_delta",
    "malliavin_vega",
    "pathwise_delta",
    "pathwise_vega",
]
