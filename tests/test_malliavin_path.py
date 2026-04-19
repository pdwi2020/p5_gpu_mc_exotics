from __future__ import annotations

import math

import numpy as np

from p5.malliavin_path import (
    _asian_delta_samples,
    _asian_vega_samples,
    _barrier_delta_samples,
    _lookback_delta_samples,
    _recover_brownian_increment,
    malliavin_delta_asian,
    malliavin_delta_barrier,
    malliavin_delta_lookback,
    malliavin_vega_asian,
)
from p5.models import simulate_gbm
from p5.payoffs import asian_arithmetic_call, barrier_up_out_call, lookback_fixed_call


def _stderr(samples: np.ndarray) -> float:
    return float(samples.std(ddof=1) / math.sqrt(samples.size))


def _gbm_paths(
    *,
    S0: float = 100.0,
    sigma: float = 0.2,
    r: float = 0.05,
    T: float = 1.0,
    n_paths: int,
    n_steps: int = 100,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    normals = np.random.default_rng(seed).standard_normal((n_paths, n_steps))
    paths = simulate_gbm(S0=S0, r=r, sigma=sigma, T=T, n_steps=n_steps, n_paths=n_paths, normals=normals)
    return paths, normals


def test_recover_brownian_increment_unbiased() -> None:
    paths, _ = _gbm_paths(n_paths=100_000)
    recovered = _recover_brownian_increment(paths, S0=100.0, sigma=0.2, r=0.05, T=1.0)
    assert abs(float(recovered.mean())) <= 0.02
    assert abs(float(recovered.std(ddof=1)) - 1.0) <= 0.02


def test_malliavin_delta_asian_matches_finite_difference() -> None:
    paths, normals = _gbm_paths(n_paths=80_000)
    samples = _asian_delta_samples(paths, 100.0, 0.2, 0.05, 1.0, 100.0, "call")
    value = malliavin_delta_asian(paths, 100.0, 0.2, 0.05, 1.0, 100.0)
    up = simulate_gbm(S0=100.5, r=0.05, sigma=0.2, T=1.0, n_steps=100, n_paths=80_000, normals=normals)
    dn = simulate_gbm(S0=99.5, r=0.05, sigma=0.2, T=1.0, n_steps=100, n_paths=80_000, normals=normals)
    fd = (asian_arithmetic_call(up, 100.0, 0.05, 1.0) - asian_arithmetic_call(dn, 100.0, 0.05, 1.0)) / 1.0
    combined = math.sqrt(_stderr(samples) ** 2 + _stderr(fd) ** 2)
    assert value == np.mean(samples)
    assert abs(value - float(fd.mean())) <= 3.0 * combined


def test_malliavin_vega_asian_matches_finite_difference() -> None:
    paths, normals = _gbm_paths(n_paths=80_000)
    samples = _asian_vega_samples(paths, 100.0, 0.2, 0.05, 1.0, 100.0, "call")
    value = malliavin_vega_asian(paths, 100.0, 0.2, 0.05, 1.0, 100.0)
    up = simulate_gbm(S0=100.0, r=0.05, sigma=0.205, T=1.0, n_steps=100, n_paths=80_000, normals=normals)
    dn = simulate_gbm(S0=100.0, r=0.05, sigma=0.195, T=1.0, n_steps=100, n_paths=80_000, normals=normals)
    fd = (asian_arithmetic_call(up, 100.0, 0.05, 1.0) - asian_arithmetic_call(dn, 100.0, 0.05, 1.0)) / 0.01
    combined = math.sqrt(_stderr(samples) ** 2 + _stderr(fd) ** 2)
    assert value == np.mean(samples)
    assert abs(value - float(fd.mean())) <= 3.0 * combined


def test_malliavin_delta_lookback_matches_finite_difference() -> None:
    paths, normals = _gbm_paths(n_paths=80_000)
    samples = _lookback_delta_samples(paths, 100.0, 0.2, 0.05, 1.0, 100.0, "call")
    value = malliavin_delta_lookback(paths, 100.0, 0.2, 0.05, 1.0, K=100.0)
    up = simulate_gbm(S0=100.5, r=0.05, sigma=0.2, T=1.0, n_steps=100, n_paths=80_000, normals=normals)
    dn = simulate_gbm(S0=99.5, r=0.05, sigma=0.2, T=1.0, n_steps=100, n_paths=80_000, normals=normals)
    fd = (lookback_fixed_call(up, 100.0, 0.05, 1.0) - lookback_fixed_call(dn, 100.0, 0.05, 1.0)) / 1.0
    combined = math.sqrt(_stderr(samples) ** 2 + _stderr(fd) ** 2)
    assert value == np.mean(samples)
    assert abs(value - float(fd.mean())) <= 3.0 * combined


def test_malliavin_delta_barrier_smoother_than_fd() -> None:
    paths, normals = _gbm_paths(n_paths=60_000)
    samples = _barrier_delta_samples(paths, 100.0, 0.2, 0.05, 1.0, 100.0, 110.0)
    value = malliavin_delta_barrier(paths, 100.0, 0.2, 0.05, 1.0, 100.0, 110.0)
    up = simulate_gbm(S0=100.5, r=0.05, sigma=0.2, T=1.0, n_steps=100, n_paths=60_000, normals=normals)
    dn = simulate_gbm(S0=99.5, r=0.05, sigma=0.2, T=1.0, n_steps=100, n_paths=60_000, normals=normals)
    fd = (barrier_up_out_call(up, 100.0, 110.0, 0.05, 1.0) - barrier_up_out_call(dn, 100.0, 110.0, 0.05, 1.0)) / 1.0
    assert value == np.mean(samples)
    assert _stderr(samples) <= 0.9 * _stderr(fd)
