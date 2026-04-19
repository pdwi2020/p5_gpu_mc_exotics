from __future__ import annotations

"""Path-dependent Malliavin Greek estimators under discretely sampled GBM.

References:
- Fournié, Lasry, Lebuchoux, Lions, Touzi (1999), section 3.
- Glasserman (2004), section 7.2.
- Cont and Tankov (2003), section 11.

The arithmetic-Asian weights below use a discrete-time integration-by-parts
identity for the sampled average. For non-smooth path payoffs such as lookbacks
and barriers, the Delta estimator uses the discrete Gaussian Malliavin weight
on the first Brownian increment, which avoids differentiating the payoff kink
directly on the simulation grid.
"""

import math

import numpy as np
from numpy.typing import NDArray

from p5.payoffs import asian_arithmetic_call, barrier_up_out_call, lookback_fixed_call


Array = NDArray[np.float64]


def _paths_array(paths: NDArray[np.float64]) -> Array:
    arr = np.asarray(paths, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        raise ValueError(f"paths must have shape (n_paths, n_steps + 1); received {arr.shape}")
    return arr


def _discount(r: float, T: float) -> float:
    return math.exp(-r * T)


def _times(n_steps: int, T: float) -> Array:
    return np.linspace(T / n_steps, T, n_steps, dtype=np.float64)


def _brownian_path(paths: Array, S0: float, sigma: float, r: float, T: float) -> Array:
    times = _times(paths.shape[1] - 1, T)
    obs = np.clip(paths[:, 1:], 1e-12, None)
    drift = (r - 0.5 * sigma**2) * times[None, :]
    return (np.log(obs / S0) - drift) / sigma


def _first_increment_delta_weight(paths: Array, S0: float, sigma: float, r: float, T: float) -> Array:
    dt = T / (paths.shape[1] - 1)
    log_step = np.log(np.clip(paths[:, 1] / S0, 1e-12, None))
    z1 = (log_step - (r - 0.5 * sigma**2) * dt) / (sigma * math.sqrt(dt))
    return z1 / (S0 * sigma * math.sqrt(dt))


def _asian_discounted_payoff(paths: Array, K: float, r: float, T: float, kind: str) -> Array:
    average = paths[:, 1:].mean(axis=1)
    discount = _discount(r, T)
    if kind.lower() == "call":
        return discount * np.maximum(average - K, 0.0)
    if kind.lower() == "put":
        return discount * np.maximum(K - average, 0.0)
    raise ValueError("kind must be 'call' or 'put'")


def _lookback_discounted_payoff(paths: Array, K: float | None, r: float, T: float, kind: str, S0: float) -> Array:
    discount = _discount(r, T)
    normalized = kind.lower()
    if normalized in {"call", "fixed_call", "lookback_fixed_call"}:
        strike = S0 if K is None else float(K)
        return lookback_fixed_call(paths, strike, r, T)
    if normalized in {"floating_call", "lookback_floating_call"}:
        return discount * np.maximum(paths[:, -1] - paths.min(axis=1), 0.0)
    raise ValueError("Unsupported lookback kind")


def _asian_delta_samples(paths: Array, S0: float, sigma: float, r: float, T: float, K: float, kind: str) -> Array:
    obs = paths[:, 1:]
    times = _times(obs.shape[1], T)
    average = obs.mean(axis=1)
    weighted = (obs * times[None, :]).mean(axis=1)
    weighted_sq = (obs * (times[None, :] ** 2)).mean(axis=1)
    w_t = _recover_brownian_increment(paths, S0, sigma, r, T)
    payoff = _asian_discounted_payoff(paths, K, r, T, kind)
    weight = average * w_t / (S0 * sigma * weighted) - 1.0 / S0 + average * weighted_sq / (S0 * weighted**2)
    return payoff * weight


def _asian_vega_samples(paths: Array, S0: float, sigma: float, r: float, T: float, K: float, kind: str) -> Array:
    obs = paths[:, 1:]
    times = _times(obs.shape[1], T)
    brownian = _brownian_path(paths, S0, sigma, r, T)
    average = obs.mean(axis=1)
    weighted = (obs * times[None, :]).mean(axis=1)
    weighted_sq = (obs * (times[None, :] ** 2)).mean(axis=1)
    y_sigma = (obs * (brownian - sigma * times[None, :])).mean(axis=1)
    y_sigma_weighted = (obs * times[None, :] * (brownian - sigma * times[None, :])).mean(axis=1)
    w_t = _recover_brownian_increment(paths, S0, sigma, r, T)
    payoff = _asian_discounted_payoff(paths, K, r, T, kind)
    weight = (
        y_sigma * w_t / (sigma * weighted)
        - y_sigma_weighted / weighted
        - 1.0 / sigma
        + y_sigma * weighted_sq / (weighted**2)
    )
    return payoff * weight


def _lookback_delta_samples(
    paths: Array,
    S0: float,
    sigma: float,
    r: float,
    T: float,
    K: float | None,
    kind: str,
) -> Array:
    payoff = _lookback_discounted_payoff(paths, K, r, T, kind, S0)
    return payoff * _first_increment_delta_weight(paths, S0, sigma, r, T)


def _barrier_delta_samples(paths: Array, S0: float, sigma: float, r: float, T: float, K: float, B: float) -> Array:
    payoff = barrier_up_out_call(paths, K=K, H=B, r=r, T=T)
    return payoff * _first_increment_delta_weight(paths, S0, sigma, r, T)


def _recover_brownian_increment(
    paths: NDArray[np.float64],
    S0: float,
    sigma: float,
    r: float,
    T: float,
) -> Array:
    arr = _paths_array(paths)
    terminal = np.clip(arr[:, -1], 1e-12, None)
    drift = (r - 0.5 * sigma**2) * T
    return (np.log(terminal / S0) - drift) / sigma


def malliavin_delta_asian(
    paths: NDArray[np.float64],
    S0: float,
    sigma: float,
    r: float,
    T: float,
    K: float,
    kind: str = "call",
) -> float:
    arr = _paths_array(paths)
    return float(_asian_delta_samples(arr, S0, sigma, r, T, K, kind).mean())


def malliavin_vega_asian(
    paths: NDArray[np.float64],
    S0: float,
    sigma: float,
    r: float,
    T: float,
    K: float,
    kind: str = "call",
) -> float:
    arr = _paths_array(paths)
    return float(_asian_vega_samples(arr, S0, sigma, r, T, K, kind).mean())


def malliavin_delta_lookback(
    paths: NDArray[np.float64],
    S0: float,
    sigma: float,
    r: float,
    T: float,
    K: float | None = None,
    kind: str = "call",
) -> float:
    arr = _paths_array(paths)
    return float(_lookback_delta_samples(arr, S0, sigma, r, T, K, kind).mean())


def malliavin_delta_barrier(
    paths: NDArray[np.float64],
    S0: float,
    sigma: float,
    r: float,
    T: float,
    K: float,
    B: float,
    kind: str = "up_and_out_call",
) -> float:
    if kind.lower() not in {"up_and_out_call", "barrier_up_out_call"}:
        raise ValueError("Only up-and-out calls are supported")
    arr = _paths_array(paths)
    return float(_barrier_delta_samples(arr, S0, sigma, r, T, K, B).mean())


__all__ = [
    "_recover_brownian_increment",
    "malliavin_delta_asian",
    "malliavin_delta_barrier",
    "malliavin_delta_lookback",
    "malliavin_vega_asian",
]
