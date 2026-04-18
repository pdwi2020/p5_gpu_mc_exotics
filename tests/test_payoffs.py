from __future__ import annotations

import math

import numpy as np

from p5.models import simulate_gbm
from p5.payoffs import (
    asian_geometric_call,
    barrier_up_out_call,
    european_call,
    geometric_asian_call_closed_form,
    lookback_fixed_call,
)


def test_european_call_positive() -> None:
    paths = simulate_gbm(
        S0=100.0,
        r=0.05,
        sigma=0.2,
        T=1.0,
        n_steps=64,
        n_paths=2_000,
        seed=23,
    )
    payoff = european_call(paths, K=100.0, r=0.05, T=1.0)
    assert np.all(payoff >= 0.0)


def test_asian_geometric_vs_bs() -> None:
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    n_steps = 52
    n_paths = 80_000
    paths = simulate_gbm(
        S0=S0,
        r=r,
        sigma=sigma,
        T=T,
        n_steps=n_steps,
        n_paths=n_paths,
        seed=29,
    )
    samples = asian_geometric_call(paths, K=K, r=r, T=T)
    mc_price = samples.mean()
    stderr = samples.std(ddof=1) / math.sqrt(n_paths)
    closed_form = geometric_asian_call_closed_form(S0=S0, K=K, r=r, sigma=sigma, T=T, n_obs=n_steps)
    assert abs(mc_price - closed_form) <= 3.0 * stderr


def test_barrier_knockout() -> None:
    paths = np.full((32, 8), 125.0)
    payoff = barrier_up_out_call(paths, K=100.0, H=120.0, r=0.05, T=1.0)
    assert np.allclose(payoff, 0.0)


def test_lookback_ge_european() -> None:
    paths = np.array(
        [
            [100.0, 105.0, 110.0, 102.0],
            [100.0, 98.0, 101.0, 99.0],
            [100.0, 120.0, 118.0, 115.0],
        ]
    )
    lookback = lookback_fixed_call(paths, K=100.0, r=0.01, T=1.0)
    vanilla = european_call(paths, K=100.0, r=0.01, T=1.0)
    assert np.all(lookback >= vanilla)
