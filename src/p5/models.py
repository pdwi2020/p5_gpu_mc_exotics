from __future__ import annotations

import math
from dataclasses import asdict, is_dataclass
from typing import Any, Mapping, Optional

import numpy as np
from numpy.typing import NDArray

from p5.bates import BatesParams
from p5.hhw import HHWParams

Array = NDArray[np.float64]
ModelParams = BatesParams | HHWParams


def _make_rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)


def _antithetic_normals(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    antithetic: bool,
) -> Array:
    if not antithetic:
        return rng.standard_normal(shape).astype(np.float64)
    half = (shape[0] + 1) // 2
    base = rng.standard_normal((half, *shape[1:])).astype(np.float64)
    return np.concatenate([base, -base], axis=0)[: shape[0]]


def _prepare_normals(
    n_paths: int,
    n_steps: int,
    seed: Optional[int],
    normals: Optional[np.ndarray],
    antithetic: bool,
    n_factors: int = 1,
) -> Array:
    if normals is not None:
        expected = (n_paths, n_steps) if n_factors == 1 else (n_paths, n_steps, n_factors)
        arr = np.asarray(normals, dtype=np.float64)
        if arr.shape != expected:
            raise ValueError(f"Expected normals with shape {expected}, received {arr.shape}")
        return arr

    rng = _make_rng(seed)
    shape = (n_paths, n_steps) if n_factors == 1 else (n_paths, n_steps, n_factors)
    return _antithetic_normals(rng, shape, antithetic)


def simulate_gbm(
    S0: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: Optional[int] = None,
    normals: Optional[np.ndarray] = None,
    antithetic: bool = False,
) -> Array:
    """Exact GBM discretization with vectorized path generation."""
    z = _prepare_normals(n_paths, n_steps, seed, normals, antithetic, n_factors=1)
    dt = T / n_steps
    drift = (r - 0.5 * sigma**2) * dt
    diffusion = sigma * math.sqrt(dt)
    growth = np.exp(drift + diffusion * z)
    paths = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    paths[:, 0] = S0
    paths[:, 1:] = S0 * np.cumprod(growth, axis=1)
    return paths


def simulate_heston(
    S0: float,
    v0: float,
    r: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: Optional[int] = None,
    normals: Optional[np.ndarray] = None,
    antithetic: bool = False,
) -> tuple[Array, Array]:
    """Full-truncation Euler for variance with correlated Brownian shocks."""
    z = _prepare_normals(n_paths, n_steps, seed, normals, antithetic, n_factors=2)
    z_s = z[:, :, 0]
    z_v = rho * z_s + math.sqrt(max(1.0 - rho**2, 0.0)) * z[:, :, 1]

    dt = T / n_steps
    sqrt_dt = math.sqrt(dt)
    s = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    v = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    s[:, 0] = S0
    v[:, 0] = np.maximum(v0, 0.0)

    for step in range(n_steps):
        v_pos = np.maximum(v[:, step], 0.0)
        s[:, step + 1] = s[:, step] * np.exp(
            (r - 0.5 * v_pos) * dt + np.sqrt(v_pos) * sqrt_dt * z_s[:, step]
        )
        v_next = (
            v[:, step]
            + kappa * (theta - v_pos) * dt
            + xi * np.sqrt(v_pos) * sqrt_dt * z_v[:, step]
        )
        v[:, step + 1] = np.maximum(v_next, 0.0)

    return s, v


def simulate_bates(
    S0: float,
    v0: float,
    r: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    lambda_j: float,
    mu_j: float,
    sigma_j: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: Optional[int] = None,
    normals: Optional[np.ndarray] = None,
    jump_log_returns: Optional[np.ndarray] = None,
    antithetic: bool = False,
) -> Array:
    """Heston dynamics with Merton jump increments added in log space."""
    z = _prepare_normals(n_paths, n_steps, seed, normals, antithetic, n_factors=2)
    z_s = z[:, :, 0]
    z_v = rho * z_s + math.sqrt(max(1.0 - rho**2, 0.0)) * z[:, :, 1]

    dt = T / n_steps
    sqrt_dt = math.sqrt(dt)
    if jump_log_returns is None:
        rng = _make_rng(None if seed is None else seed + 10_003)
        jump_counts = rng.poisson(lambda_j * dt, size=(n_paths, n_steps))
        jump_normals = _antithetic_normals(rng, (n_paths, n_steps), antithetic=False)
        jump_log = jump_counts * mu_j + np.sqrt(jump_counts) * sigma_j * jump_normals
    else:
        jump_log = np.asarray(jump_log_returns, dtype=np.float64)
        expected = (n_paths, n_steps)
        if jump_log.shape != expected:
            raise ValueError(f"Expected jump_log_returns with shape {expected}, received {jump_log.shape}")

    compensator = lambda_j * (math.exp(mu_j + 0.5 * sigma_j**2) - 1.0)
    s = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    v = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    s[:, 0] = S0
    v[:, 0] = np.maximum(v0, 0.0)

    for step in range(n_steps):
        v_pos = np.maximum(v[:, step], 0.0)
        s[:, step + 1] = s[:, step] * np.exp(
            (r - compensator - 0.5 * v_pos) * dt
            + np.sqrt(v_pos) * sqrt_dt * z_s[:, step]
            + jump_log[:, step]
        )
        v_next = (
            v[:, step]
            + kappa * (theta - v_pos) * dt
            + xi * np.sqrt(v_pos) * sqrt_dt * z_v[:, step]
        )
        v[:, step + 1] = np.maximum(v_next, 0.0)

    return s


def normalize_model_name(model: str) -> str:
    normalized = model.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "hestonhullwhite": "hhw",
        "heston_hull_white": "hhw",
    }
    return aliases.get(normalized, normalized)


def _normalized_mapping(payload: Mapping[str, Any]) -> dict[str, Any]:
    aliases = {
        "S0": "s0",
        "xi": "sigma_v",
    }
    normalized: dict[str, Any] = {}
    for key, value in payload.items():
        normalized[aliases.get(key, key)] = value
    return normalized


def ensure_bates_params(params: BatesParams | Mapping[str, Any]) -> BatesParams:
    if isinstance(params, BatesParams):
        return params
    data = _normalized_mapping(params)
    data.setdefault("q", 0.0)
    return BatesParams(
        s0=float(data["s0"]),
        r=float(data["r"]),
        q=float(data["q"]),
        kappa=float(data["kappa"]),
        theta=float(data["theta"]),
        sigma_v=float(data["sigma_v"]),
        rho=float(data["rho"]),
        v0=float(data["v0"]),
        lambda_j=float(data.get("lambda_j", 0.0)),
        mu_j=float(data.get("mu_j", 0.0)),
        sigma_j=float(data.get("sigma_j", 0.0)),
    )


def ensure_hhw_params(params: HHWParams | Mapping[str, Any]) -> HHWParams:
    if isinstance(params, HHWParams):
        return params
    data = _normalized_mapping(params)
    theta_curve = data.get("theta_r_curve")
    if theta_curve is None:
        raise ValueError("HHW params require a theta_r_curve callable")
    return HHWParams(
        s0=float(data["s0"]),
        q=float(data.get("q", 0.0)),
        kappa=float(data["kappa"]),
        theta_v=float(data["theta_v"]),
        sigma_v=float(data["sigma_v"]),
        rho_sv=float(data["rho_sv"]),
        v0=float(data["v0"]),
        a=float(data["a"]),
        sigma_r=float(data["sigma_r"]),
        rho_sr=float(data["rho_sr"]),
        rho_vr=float(data["rho_vr"]),
        theta_r_curve=theta_curve,
    )


def make_model_params(model: str, params: ModelParams | Mapping[str, Any] | None = None, **kwargs: Any) -> ModelParams:
    payload = params if params is not None else kwargs
    if is_dataclass(payload):
        return payload  # type: ignore[return-value]
    if not isinstance(payload, Mapping):
        raise TypeError("Model params must be a dataclass instance or mapping")
    normalized = normalize_model_name(model)
    if normalized == "bates":
        return ensure_bates_params(payload)
    if normalized == "hhw":
        return ensure_hhw_params(payload)
    raise ValueError(f"Unsupported model '{model}'")


def model_params_dict(params: ModelParams | Mapping[str, Any]) -> dict[str, Any]:
    if is_dataclass(params):
        return asdict(params)  # type: ignore[arg-type]
    return dict(params)
