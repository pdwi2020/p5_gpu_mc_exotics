from __future__ import annotations

import math

import torch

from p5.bates import BatesParams, heston_european_call_price
from p5.gpu_kernels import get_device, gpu_simulate_hhw
from p5.hhw import HHWParams, flat_theta_r_curve, hhw_european_call_price


def _hhw_params(**overrides: float) -> HHWParams:
    a = float(overrides.get("a", 0.7))
    rate = float(overrides.pop("rate", 0.03))
    payload = {
        "s0": 100.0,
        "q": 0.01,
        "kappa": 1.8,
        "theta_v": 0.04,
        "sigma_v": 0.25,
        "rho_sv": -0.55,
        "v0": 0.04,
        "a": a,
        "sigma_r": 0.015,
        "rho_sr": 0.25,
        "rho_vr": -0.15,
        "theta_r_curve": flat_theta_r_curve(rate, a),
    }
    payload.update(overrides)
    return HHWParams(**payload)


def _var_rate_integral(a: float, sigma_r: float, T: float) -> float:
    if abs(a) < 1e-14:
        return sigma_r**2 * T**3 / 3.0
    return sigma_r**2 * (
        T
        - 2.0 * (1.0 - math.exp(-a * T)) / a
        + (1.0 - math.exp(-2.0 * a * T)) / (2.0 * a)
    ) / a**2


def _cov_rate_spot(a: float, sigma_r: float, rho_sr: float, vol: float, T: float) -> float:
    if abs(a) < 1e-14:
        return sigma_r * rho_sr * math.sqrt(vol) * T**2 / 2.0
    loading = (a * T - 1.0 + math.exp(-a * T)) / a**2
    return sigma_r * rho_sr * math.sqrt(vol) * loading


def test_hhw_collapses_to_heston_when_sigma_r_zero() -> None:
    params = _hhw_params(rate=0.03, sigma_r=0.0)
    heston_params = BatesParams(
        s0=params.s0,
        r=0.03,
        q=params.q,
        kappa=params.kappa,
        theta=params.theta_v,
        sigma_v=params.sigma_v,
        rho=params.rho_sv,
        v0=params.v0,
        lambda_j=0.0,
        mu_j=0.0,
        sigma_j=0.0,
    )
    hhw_price = hhw_european_call_price(100.0, params, 1.0)
    heston_price = heston_european_call_price(100.0, heston_params, 1.0)
    assert abs(hhw_price - heston_price) <= 1e-3


def test_hhw_gpu_simulation_terminal_distribution_moments() -> None:
    device = get_device("cpu")
    params = _hhw_params(
        rate=0.05,
        sigma_v=0.0,
        theta_v=0.04,
        v0=0.04,
        rho_sv=0.0,
        sigma_r=0.02,
        rho_sr=0.35,
        rho_vr=0.0,
    )
    T = 1.0
    log_paths, _ = gpu_simulate_hhw(
        params=params,
        T=T,
        n_steps=160,
        n_paths=100_000,
        device=device,
        seed=42,
        antithetic=True,
    )
    log_returns = log_paths[:, -1] - math.log(params.s0)
    empirical_mean = float(log_returns.mean().item())
    empirical_var = float(log_returns.var(unbiased=True).item())
    theoretical_mean = (0.05 - params.q - 0.5 * params.v0) * T
    theoretical_var = params.v0 * T + _var_rate_integral(params.a, params.sigma_r, T) + 2.0 * _cov_rate_spot(
        params.a,
        params.sigma_r,
        params.rho_sr,
        params.v0,
        T,
    )
    assert abs(empirical_mean - theoretical_mean) / abs(theoretical_mean) <= 0.05
    assert abs(empirical_var - theoretical_var) / theoretical_var <= 0.05


def test_hhw_short_rate_paths_have_correct_drift() -> None:
    device = get_device("cpu")
    params = _hhw_params(rate=0.025, sigma_r=0.03)
    T = 1.0
    _, r_paths = gpu_simulate_hhw(
        params=params,
        T=T,
        n_steps=200,
        n_paths=100_000,
        device=device,
        seed=17,
        antithetic=True,
    )
    terminal = r_paths[:, -1]
    target = params.mean_short_rate(T)
    stderr = float((terminal.std(unbiased=True) / math.sqrt(terminal.numel())).item())
    assert abs(float(terminal.mean().item()) - target) <= 3.0 * stderr + 1e-3
