from __future__ import annotations

import numpy as np

from p5.mc_mlmc import MLMCPricer
from p5.mc_standard import price_mc
from p5.payoffs import european_call


def _make_pricer() -> MLMCPricer:
    model_params = {
        "S0": 100.0,
        "r": 0.05,
        "sigma": 0.2,
        "T": 1.0,
        "n_steps": 4,
        "seed": 31,
    }
    payoff_params = {
        "K": 100.0,
        "r": 0.05,
        "T": 1.0,
    }
    return MLMCPricer(
        model_type="gbm",
        payoff_type="european_call",
        model_params=model_params,
        payoff_params=payoff_params,
        M=2,
        L_max=5,
    )


def _fine_euler_model(pricer: MLMCPricer):
    n_steps = pricer._steps_for_level(pricer.L_max)

    def model(n_paths: int, seed: int | None = None, antithetic: bool = False):
        rng = np.random.default_rng(seed)
        if antithetic:
            half = (n_paths + 1) // 2
            base = rng.standard_normal((half, n_steps))
            normals = np.concatenate([base, -base], axis=0)[:n_paths]
        else:
            normals = rng.standard_normal((n_paths, n_steps))
        return pricer._simulate_gbm_euler(normals)

    return model


def test_mlmc_vs_standard_european_call() -> None:
    pricer = _make_pricer()
    model = _fine_euler_model(pricer)
    payoff = lambda paths: european_call(paths, K=100.0, r=0.05, T=1.0)
    mc_price, mc_stderr, _ = price_mc(model, payoff, n_paths=40_000, seed=37)
    mlmc_price, mlmc_stderr, _, _ = pricer.price(epsilon=0.02)
    assert abs(mlmc_price - mc_price) <= 2.0 * (mlmc_stderr + mc_stderr)


def test_level_correction_mean_decays() -> None:
    pricer = _make_pricer()
    means = []
    for level in range(1, 5):
        fine, coarse = pricer._simulate_level(level, 6_000, seed=41 + level)
        means.append(abs((fine - coarse).mean()))
    slope, _ = np.polyfit(np.arange(1, 5), np.log(np.clip(means, 1e-14, None)), 1)
    assert means[-1] < means[0]
    assert slope < 0.0


def test_level_correction_variance_decays() -> None:
    pricer = _make_pricer()
    variances = []
    for level in range(1, 5):
        fine, coarse = pricer._simulate_level(level, 6_000, seed=53 + level)
        variances.append((fine - coarse).var(ddof=1))
    assert variances[-1] < variances[0]
    assert all(curr <= prev * 1.15 for prev, curr in zip(variances, variances[1:]))


def test_n_levels_optimal() -> None:
    pricer = _make_pricer()
    rates = pricer.estimate_rates(n_pilot=3_000)
    allocations = pricer.optimal_n_levels(
        epsilon=0.02,
        alpha=rates["alpha"],
        beta=rates["beta"],
        gamma=rates["gamma"],
    )
    levels = sorted(allocations)
    assert allocations[levels[0]] >= allocations[levels[-1]]
