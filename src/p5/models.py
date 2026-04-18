from __future__ import annotations

import math
from typing import Optional

import numpy as np
from numpy.typing import NDArray


Array = NDArray[np.float64]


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
