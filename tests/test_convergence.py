from __future__ import annotations

from p5.convergence import estimate_convergence_rates, run_convergence_study
from p5.mc_mlmc import MLMCPricer


def _make_pricer() -> MLMCPricer:
    model_params = {
        "S0": 100.0,
        "r": 0.05,
        "sigma": 0.2,
        "T": 1.0,
        "n_steps": 4,
        "seed": 61,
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


def test_convergence_rates_gbm() -> None:
    pricer = _make_pricer()
    df = run_convergence_study(pricer, levels=[0, 1, 2, 3, 4, 5], n_pilot=4_000)
    rates = estimate_convergence_rates(df)
    assert 0.5 <= rates["beta"] <= 1.5


def test_rates_dict_keys() -> None:
    pricer = _make_pricer()
    df = run_convergence_study(pricer, levels=[0, 1, 2, 3], n_pilot=2_000)
    rates = estimate_convergence_rates(df)
    assert {"alpha", "beta", "gamma"} <= set(rates)
