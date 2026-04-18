from __future__ import annotations

import math

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.stats import norm


Array = NDArray[np.float64]
PathLike = Array | torch.Tensor


def _discount(r: float, T: float) -> float:
    return math.exp(-r * T)


def european_call(paths: Array, K: float, r: float, T: float) -> Array:
    return _discount(r, T) * np.maximum(paths[:, -1] - K, 0.0)


def european_put(paths: Array, K: float, r: float, T: float) -> Array:
    return _discount(r, T) * np.maximum(K - paths[:, -1], 0.0)


def american_put(paths: PathLike, K: float) -> PathLike:
    if isinstance(paths, torch.Tensor):
        return torch.clamp(K - paths[:, 1:].transpose(0, 1), min=0.0)
    arr = np.asarray(paths, dtype=np.float64)
    return np.maximum(K - arr[:, 1:].T, 0.0)


def american_call(paths: PathLike, K: float) -> PathLike:
    if isinstance(paths, torch.Tensor):
        return torch.clamp(paths[:, 1:].transpose(0, 1) - K, min=0.0)
    arr = np.asarray(paths, dtype=np.float64)
    return np.maximum(arr[:, 1:].T - K, 0.0)


def barrier_up_out_call(paths: Array, K: float, H: float, r: float, T: float) -> Array:
    knocked_out = np.any(paths >= H, axis=1)
    vanilla = np.maximum(paths[:, -1] - K, 0.0)
    return _discount(r, T) * np.where(knocked_out, 0.0, vanilla)


def barrier_down_in_put(paths: Array, K: float, H: float, r: float, T: float) -> Array:
    knocked_in = np.any(paths <= H, axis=1)
    vanilla = np.maximum(K - paths[:, -1], 0.0)
    return _discount(r, T) * np.where(knocked_in, vanilla, 0.0)


def asian_arithmetic_call(paths: Array, K: float, r: float, T: float) -> Array:
    avg = paths[:, 1:].mean(axis=1)
    return _discount(r, T) * np.maximum(avg - K, 0.0)


def asian_geometric_call(paths: Array, K: float, r: float, T: float) -> Array:
    log_avg = np.log(np.clip(paths[:, 1:], 1e-12, None)).mean(axis=1)
    geo_avg = np.exp(log_avg)
    return _discount(r, T) * np.maximum(geo_avg - K, 0.0)


def lookback_fixed_call(paths: Array, K: float, r: float, T: float) -> Array:
    running_max = paths.max(axis=1)
    return _discount(r, T) * np.maximum(running_max - K, 0.0)


def geometric_asian_call_closed_form(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_obs: int,
) -> float:
    """Closed form for a discretely monitored geometric Asian call."""
    mu = math.log(S0) + (r - 0.5 * sigma**2) * T * (n_obs + 1) / (2.0 * n_obs)
    var = sigma**2 * T * (n_obs + 1) * (2 * n_obs + 1) / (6.0 * n_obs**2)
    vol = math.sqrt(max(var, 1e-16))
    d1 = (mu - math.log(K) + var) / vol
    d2 = d1 - vol
    return _discount(r, T) * (math.exp(mu + 0.5 * var) * norm.cdf(d1) - K * norm.cdf(d2))
