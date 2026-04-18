from __future__ import annotations

import math

import numpy as np
import torch

from p5.gpu_kernels import get_device, gpu_payoff_european_call, gpu_price, gpu_simulate_gbm
from p5.mc_qmc import price_qmc, sobol_normal
from p5.mc_standard import control_variate_price, price_mc
from p5.models import simulate_gbm
from p5.payoffs import european_call


def test_sobol_normal_shape_and_finiteness() -> None:
    draws = sobol_normal(n_paths=64, n_dims=12, seed=5)
    assert draws.shape == (64, 12)
    assert np.isfinite(draws).all()


def test_price_qmc_close_to_standard_mc_for_gbm_european_call() -> None:
    model = lambda n_paths, seed=None, antithetic=False: simulate_gbm(
        S0=100.0,
        r=0.05,
        sigma=0.2,
        T=1.0,
        n_steps=16,
        n_paths=n_paths,
        seed=seed,
        antithetic=antithetic,
    )

    def model_sobol(n_paths: int, seed: int = 42):
        normals = sobol_normal(n_paths=n_paths, n_dims=16, seed=seed)
        return simulate_gbm(
            S0=100.0,
            r=0.05,
            sigma=0.2,
            T=1.0,
            n_steps=16,
            n_paths=n_paths,
            normals=normals,
        )

    payoff = lambda paths: european_call(paths, K=100.0, r=0.05, T=1.0)
    mc_price, mc_stderr, _ = price_mc(model, payoff, n_paths=4_096, seed=13)
    qmc_price, qmc_stderr = price_qmc(model_sobol, payoff, n_paths=4_096)
    assert abs(mc_price - qmc_price) <= 2.0 * (mc_stderr + qmc_stderr)


def test_control_variate_price_is_finite() -> None:
    model = lambda n_paths, seed=None, antithetic=False: simulate_gbm(
        S0=100.0,
        r=0.05,
        sigma=0.2,
        T=1.0,
        n_steps=32,
        n_paths=n_paths,
        seed=seed,
        antithetic=antithetic,
    )
    exotic = lambda paths: np.exp(-0.05) * np.maximum(paths[:, 1:].mean(axis=1) - 100.0, 0.0)
    control = lambda paths: european_call(paths, K=100.0, r=0.05, T=1.0)
    control_true = 10.4506
    price, stderr, elapsed = control_variate_price(
        model,
        exotic_payoff_fn=exotic,
        control_payoff_fn=control,
        control_true_price=control_true,
        n_paths=2_048,
        seed=17,
    )
    assert math.isfinite(price)
    assert math.isfinite(stderr)
    assert elapsed > 0.0


def test_gpu_helpers_price_on_cpu_backend() -> None:
    device = get_device("cpu")
    model_fn = lambda n_paths, device: gpu_simulate_gbm(
        S0=100.0,
        r=0.05,
        sigma=0.2,
        T=1.0,
        n_steps=16,
        n_paths=n_paths,
        device=device,
        seed=23,
    )
    payoff_fn = lambda paths: gpu_payoff_european_call(paths, K=100.0, r=0.05, T=1.0)
    price, stderr = gpu_price(model_fn, payoff_fn, n_paths=2_048, device=device)
    assert isinstance(price, float)
    assert isinstance(stderr, float)
    assert price > 0.0
    assert stderr > 0.0
    assert torch.isfinite(torch.tensor([price, stderr])).all()
