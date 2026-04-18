from __future__ import annotations

import math

import numpy as np
from scipy.stats import kstest

from p5.models import simulate_bates, simulate_gbm, simulate_heston


def test_gbm_martingale() -> None:
    S0 = 100.0
    r = 0.04
    sigma = 0.2
    T = 1.0
    n_paths = 40_000
    paths = simulate_gbm(S0=S0, r=r, sigma=sigma, T=T, n_steps=252, n_paths=n_paths, seed=7)
    terminal = paths[:, -1]
    target = S0 * math.exp(r * T)
    stderr = terminal.std(ddof=1) / math.sqrt(n_paths)
    assert abs(terminal.mean() - target) <= 2.0 * stderr


def test_gbm_log_normality() -> None:
    S0 = 100.0
    r = 0.03
    sigma = 0.25
    T = 1.0
    paths = simulate_gbm(S0=S0, r=r, sigma=sigma, T=T, n_steps=126, n_paths=5_000, seed=11)
    log_terminal = np.log(paths[:, -1])
    mu = math.log(S0) + (r - 0.5 * sigma**2) * T
    std = sigma * math.sqrt(T)
    statistic = (log_terminal - mu) / std
    _, p_value = kstest(statistic, "norm")
    assert p_value > 0.01


def test_heston_variance_mean() -> None:
    v0 = 0.16
    theta = 0.04
    kappa = 2.0
    T = 2.0
    _, variances = simulate_heston(
        S0=100.0,
        v0=v0,
        r=0.03,
        kappa=kappa,
        theta=theta,
        xi=0.4,
        rho=-0.6,
        T=T,
        n_steps=252,
        n_paths=20_000,
        seed=13,
    )
    theoretical_mean = theta + (v0 - theta) * math.exp(-kappa * T)
    assert abs(variances[:, -1].mean() - theoretical_mean) < 0.01


def test_heston_no_negative_variance() -> None:
    _, variances = simulate_heston(
        S0=100.0,
        v0=0.04,
        r=0.03,
        kappa=2.0,
        theta=0.04,
        xi=0.5,
        rho=-0.7,
        T=1.0,
        n_steps=252,
        n_paths=10_000,
        seed=17,
    )
    assert variances.min() >= 0.0


def test_bates_extra_variance() -> None:
    common = {
        "S0": 100.0,
        "v0": 0.04,
        "r": 0.03,
        "kappa": 2.0,
        "theta": 0.04,
        "xi": 0.35,
        "rho": -0.5,
        "T": 1.0,
        "n_steps": 252,
        "n_paths": 20_000,
        "seed": 19,
    }
    heston_paths, _ = simulate_heston(**common)
    bates_paths = simulate_bates(
        **common,
        lambda_j=0.6,
        mu_j=-0.1,
        sigma_j=0.25,
    )
    heston_var = np.var(np.log(heston_paths[:, -1] / common["S0"]), ddof=1)
    bates_var = np.var(np.log(bates_paths[:, -1] / common["S0"]), ddof=1)
    assert bates_var > heston_var
