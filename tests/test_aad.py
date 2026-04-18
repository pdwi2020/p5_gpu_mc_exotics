from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import norm

from p5.aad import aad_price_and_greeks, build_differentiable_gbm_pricer, compare_aad_vs_finite_diff


def _bs_terms(S0: float, K: float, r: float, sigma: float, T: float) -> tuple[float, float]:
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return d1, d2


def _bs_call_price(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    d1, d2 = _bs_terms(S0, K, r, sigma, T)
    return float(S0 * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2))


def _european_call_raw(paths: torch.Tensor, params: dict[str, torch.Tensor]) -> torch.Tensor:
    strike = params.get("K", torch.tensor(100.0, dtype=paths.dtype, device=paths.device))
    return torch.clamp(paths[:, -1] - strike, min=0.0)


def _barrier_up_out_raw(paths: torch.Tensor, params: dict[str, torch.Tensor]) -> torch.Tensor:
    strike = params.get("K", torch.tensor(100.0, dtype=paths.dtype, device=paths.device))
    barrier = params.get("H", torch.tensor(125.0, dtype=paths.dtype, device=paths.device))
    vanilla = torch.clamp(paths[:, -1] - strike, min=0.0)
    return torch.where((paths >= barrier).any(dim=1), torch.zeros_like(vanilla), vanilla)


def _base_params() -> dict[str, float]:
    return {"spot": 100.0, "sigma": 0.2, "r": 0.05, "T": 1.0, "K": 100.0}


def test_aad_delta_matches_finite_difference() -> None:
    params = _base_params()
    pricer = build_differentiable_gbm_pricer(_european_call_raw, n_paths=4_096, n_steps=1, seed=7)
    comparison = compare_aad_vs_finite_diff(pricer, params, bump=1e-4)
    delta_row = comparison.loc[comparison["greek"] == "delta"].iloc[0]
    assert abs(float(delta_row["aad_value"]) - float(delta_row["fd_value"])) <= 1e-4


def test_aad_vega_matches_finite_difference() -> None:
    params = _base_params()
    pricer = build_differentiable_gbm_pricer(_european_call_raw, n_paths=4_096, n_steps=1, seed=11)
    comparison = compare_aad_vs_finite_diff(pricer, params, bump=1e-5)
    vega_row = comparison.loc[comparison["greek"] == "vega"].iloc[0]
    assert abs(float(vega_row["aad_value"]) - float(vega_row["fd_value"])) <= 1e-3


def test_aad_rho_and_theta_are_produced() -> None:
    params = _base_params()
    pricer = build_differentiable_gbm_pricer(_european_call_raw, n_paths=2_048, n_steps=1, seed=13)
    results = aad_price_and_greeks(pricer, params, greeks=["rho", "theta"])
    assert {"price", "rho", "theta"} <= set(results)
    assert math.isfinite(results["rho"])
    assert math.isfinite(results["theta"])


def test_build_differentiable_gbm_pricer_price_matches_black_scholes() -> None:
    params = _base_params()
    pricer = build_differentiable_gbm_pricer(_european_call_raw, n_paths=10_000, n_steps=1, seed=17)
    price = aad_price_and_greeks(pricer, params, greeks=[])["price"]
    assert abs(price - _bs_call_price(params["spot"], params["K"], params["r"], params["sigma"], params["T"])) <= 0.05


def test_barrier_payoff_gradients_are_finite() -> None:
    params = _base_params() | {"H": 125.0}
    pricer = build_differentiable_gbm_pricer(_barrier_up_out_raw, n_paths=8_192, n_steps=16, seed=19)
    results = aad_price_and_greeks(pricer, params, greeks=["delta", "vega"])
    assert math.isfinite(results["delta"])
    assert math.isfinite(results["vega"])
    assert abs(results["delta"]) < 5.0


def test_compare_aad_vs_finite_diff_returns_expected_dataframe() -> None:
    params = _base_params()
    pricer = build_differentiable_gbm_pricer(_european_call_raw, n_paths=2_048, n_steps=1, seed=23)
    comparison = compare_aad_vs_finite_diff(pricer, params, bump=1e-4)
    assert isinstance(comparison, pd.DataFrame)
    assert list(comparison.columns) == ["greek", "aad_value", "fd_value", "abs_diff", "rel_diff"]
    assert comparison.shape == (4, 5)


def test_no_tensor_leak_between_calls_with_same_seed() -> None:
    params = _base_params()
    pricer = build_differentiable_gbm_pricer(_european_call_raw, n_paths=2_048, n_steps=1, seed=29)
    first = aad_price_and_greeks(pricer, params, greeks=["delta", "vega"])
    second = aad_price_and_greeks(pricer, params, greeks=["delta", "vega"])
    assert first == second


def test_aad_gamma_matches_finite_difference() -> None:
    params = _base_params()
    pricer = build_differentiable_gbm_pricer(_european_call_raw, n_paths=4_096, n_steps=1, seed=31)
    aad_gamma = aad_price_and_greeks(pricer, params, greeks=["gamma"])["gamma"]

    bump = 1e-3
    upper = dict(params)
    lower = dict(params)
    upper["spot"] += bump
    lower["spot"] -= bump
    delta_up = aad_price_and_greeks(pricer, upper, greeks=["delta"])["delta"]
    delta_down = aad_price_and_greeks(pricer, lower, greeks=["delta"])["delta"]
    fd_gamma = (delta_up - delta_down) / (2.0 * bump)
    assert abs(aad_gamma - fd_gamma) <= 1e-3


def test_aad_rejects_missing_required_parameters() -> None:
    pricer = build_differentiable_gbm_pricer(_european_call_raw, n_paths=1_024, n_steps=1, seed=37)
    with pytest.raises(ValueError, match="must contain 'sigma', 'r', and 'T'"):
        aad_price_and_greeks(pricer, {"spot": 100.0, "K": 100.0}, greeks=["delta"])
