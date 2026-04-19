from __future__ import annotations

import math

import torch

from p5.bates import (
    BatesParams,
    bates_characteristic_function,
    bates_european_call_price,
    heston_european_call_price,
)
from p5.gpu_kernels import get_device, gpu_simulate_bates


def _bates_params(**overrides: float) -> BatesParams:
    payload = {
        "s0": 100.0,
        "r": 0.03,
        "q": 0.0,
        "kappa": 2.0,
        "theta": 0.04,
        "sigma_v": 0.35,
        "rho": -0.6,
        "v0": 0.04,
        "lambda_j": 0.5,
        "mu_j": -0.08,
        "sigma_j": 0.2,
    }
    payload.update(overrides)
    return BatesParams(**payload)


def test_bates_char_fn_consistency() -> None:
    value = complex(bates_characteristic_function(0.0, _bates_params(), 1.0))
    assert abs(value.real - 1.0) < 1e-12
    assert abs(value.imag) < 1e-12


def test_bates_carr_madan_matches_heston_when_lambda_j_zero() -> None:
    params = _bates_params(lambda_j=0.0, mu_j=0.0, sigma_j=0.0)
    bates_price = bates_european_call_price(100.0, params, 1.0)
    heston_price = heston_european_call_price(100.0, params, 1.0)
    assert abs(bates_price - heston_price) <= 1e-4


def test_bates_gpu_simulation_matches_carr_madan() -> None:
    device = get_device("cpu")
    params = _bates_params()
    reference = bates_european_call_price(100.0, params, 1.0)
    log_paths = gpu_simulate_bates(
        params=params,
        T=1.0,
        n_steps=200,
        n_paths=200_000,
        device=device,
        seed=42,
        antithetic=True,
    )
    terminal = torch.exp(log_paths[:, -1])
    payoffs = math.exp(-params.r) * torch.clamp(terminal - 100.0, min=0.0)
    mc_price = float(payoffs.mean().item())
    stderr = float((payoffs.std(unbiased=True) / math.sqrt(payoffs.numel())).item())
    assert abs(mc_price - reference) <= 3.0 * stderr


def test_bates_gpu_simulation_jump_count() -> None:
    device = get_device("cpu")
    params = _bates_params(
        r=0.0,
        q=0.0,
        theta=0.0,
        sigma_v=0.0,
        v0=0.0,
        lambda_j=2.0,
        mu_j=1.0,
        sigma_j=0.0,
    )
    n_steps = 200
    log_paths = gpu_simulate_bates(
        params=params,
        T=1.0,
        n_steps=n_steps,
        n_paths=50_000,
        device=device,
        seed=7,
        antithetic=True,
    )
    drift = -params.lambda_j * params.jump_compensator() / n_steps
    increments = log_paths[:, 1:] - log_paths[:, :-1]
    inferred_counts = torch.round(increments - drift).to(dtype=torch.float64)
    empirical_mean = float(inferred_counts.sum(dim=1).mean().item())
    assert abs(empirical_mean - params.lambda_j) / params.lambda_j <= 0.05
