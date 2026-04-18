from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy.stats import norm

from p5.config import P5Config
from p5.gpu_kernels import get_device
from p5.lsmc import _fit_continuation_numpy, _fit_continuation_torch, lsmc_american_price, lsmc_cashflows
from p5.models import simulate_gbm
from p5.payoffs import american_call, american_put
from p5.pricing import price_american


def _bs_call_price(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    if sigma <= 0.0 or T <= 0.0:
        return max(S0 - K * math.exp(-r * T), 0.0)
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S0 * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)


def _bs_put_price(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    if sigma <= 0.0 or T <= 0.0:
        return max(K * math.exp(-r * T) - S0, 0.0)
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)


def _gbm_lsmc_config(
    *,
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    basis: str = "polynomial",
    degree: int = 3,
    exercise_dates: int = 50,
) -> P5Config:
    config = P5Config()
    config.models.enabled = ["gbm"]
    config.payoffs.enabled = ["american_put", "american_call"]
    config.methods.enabled = ["lsmc"]
    config.simulation.S0 = S0
    config.simulation.K = K
    config.simulation.r = r
    config.simulation.T = T
    config.models.gbm.sigma = sigma
    config.methods.lsmc.basis = basis
    config.methods.lsmc.degree = degree
    config.methods.lsmc.exercise_dates = exercise_dates
    config.methods.standard_mc.use_antithetic = True
    return config


def test_american_put_gbm_positive_premium() -> None:
    config = _gbm_lsmc_config(S0=100.0, K=100.0, r=0.05, sigma=0.2, T=1.0)
    result = price_american(
        config,
        payoff_name="american_put",
        n_paths=40_000,
        n_steps=config.methods.lsmc.exercise_dates,
        backend="cpu",
        model_name="gbm",
        seed=11,
    )
    european_put = _bs_put_price(100.0, 100.0, 0.05, 0.2, 1.0)
    assert result.price > european_put


def test_american_put_upper_bound() -> None:
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    config = _gbm_lsmc_config(S0=S0, K=K, r=r, sigma=sigma, T=T)
    result = price_american(
        config,
        payoff_name="american_put",
        n_paths=40_000,
        n_steps=config.methods.lsmc.exercise_dates,
        backend="cpu",
        model_name="gbm",
        seed=13,
    )
    european_put = _bs_put_price(S0, K, r, sigma, T)
    upper_bound = max(K - S0 * math.exp(-r * T), 0.0) + european_put
    assert result.price <= upper_bound


def test_american_call_no_div_equals_european() -> None:
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    config = _gbm_lsmc_config(S0=S0, K=K, r=r, sigma=sigma, T=T)
    result = price_american(
        config,
        payoff_name="american_call",
        n_paths=60_000,
        n_steps=config.methods.lsmc.exercise_dates,
        backend="cpu",
        model_name="gbm",
        seed=17,
    )
    european_call = _bs_call_price(S0, K, r, sigma, T)
    tolerance = max(3.0 * result.stderr, 0.25)
    assert abs(result.price - european_call) <= tolerance


def test_benchmark_longstaff_schwartz_1_1() -> None:
    S0 = 36.0
    K = 40.0
    r = 0.06
    sigma = 0.2
    T = 1.0
    n_steps = 50
    n_paths = 100_000
    paths = simulate_gbm(
        S0=S0,
        r=r,
        sigma=sigma,
        T=T,
        n_steps=n_steps,
        n_paths=n_paths,
        seed=19,
        antithetic=True,
    )
    price = lsmc_american_price(
        payoff_fn=lambda value: american_put(value, K=K),
        paths=paths,
        discount_factor=math.exp(-r * T / n_steps),
        basis="laguerre",
        degree=2,
    )
    assert abs(price - 4.478) <= 0.2


def test_basis_functions() -> None:
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    n_steps = 50
    paths = simulate_gbm(
        S0=S0,
        r=r,
        sigma=sigma,
        T=T,
        n_steps=n_steps,
        n_paths=80_000,
        seed=23,
        antithetic=True,
    )
    discount_factor = math.exp(-r * T / n_steps)
    prices = [
        lsmc_american_price(lambda value: american_put(value, K=K), paths, discount_factor, basis=basis, degree=2)
        for basis in ("polynomial", "laguerre", "chebyshev")
    ]
    mean_price = float(np.mean(prices))
    assert max(prices) - min(prices) <= 0.005 * mean_price


def test_rank_deficient_regression_torch_matches_numpy() -> None:
    discount_factor = math.exp(-0.05 / 4.0)
    numpy_paths = np.full((128, 5), 80.0, dtype=np.float64)
    torch_paths = torch.full((128, 5), 80.0, dtype=torch.float64)
    numpy_price = lsmc_american_price(
        payoff_fn=lambda value: american_put(value, K=100.0),
        paths=numpy_paths,
        discount_factor=discount_factor,
        basis="chebyshev",
        degree=3,
    )
    torch_price = lsmc_american_price(
        payoff_fn=lambda value: american_put(value, K=100.0),
        paths=torch_paths,
        discount_factor=discount_factor,
        basis="chebyshev",
        degree=3,
    )
    expected = 20.0 * discount_factor
    assert abs(numpy_price - expected) < 1e-10
    assert abs(torch_price - numpy_price) < 1e-10


def test_zero_itm_paths_skip_regression() -> None:
    paths = np.full((256, 6), 80.0, dtype=np.float64)
    price = lsmc_american_price(
        payoff_fn=lambda value: american_call(value, K=100.0),
        paths=paths,
        discount_factor=math.exp(-0.03 / 5.0),
        basis="polynomial",
        degree=3,
    )
    assert price == 0.0


def test_lsmc_input_validation_and_empty_regressions() -> None:
    paths = np.full((8, 5), 100.0, dtype=np.float64)
    with pytest.raises(ValueError, match="Unsupported basis"):
        lsmc_american_price(lambda value: american_put(value, K=100.0), paths, 0.99, basis="spline")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="degree must be non-negative"):
        lsmc_american_price(lambda value: american_put(value, K=100.0), paths, 0.99, degree=-1)
    with pytest.raises(ValueError, match="discount_factor"):
        lsmc_american_price(lambda value: american_put(value, K=100.0), paths, 0.0)
    with pytest.raises(ValueError, match="paths must be 2D"):
        lsmc_american_price(lambda value: american_put(value, K=100.0), np.full(8, 100.0), 0.99)
    with pytest.raises(ValueError, match="payoff_fn must return"):
        lsmc_american_price(lambda value: np.zeros(value.shape[0]), paths, 0.99)

    empty_numpy = _fit_continuation_numpy(np.array([], dtype=np.float64), np.array([], dtype=np.float64), "polynomial", 3)
    empty_torch = _fit_continuation_torch(torch.tensor([], dtype=torch.float64), torch.tensor([], dtype=torch.float64), "polynomial", 3)
    assert empty_numpy.size == 0
    assert empty_torch.numel() == 0


def test_torch_bases_and_payoff_conversion() -> None:
    paths = torch.as_tensor(
        simulate_gbm(S0=100.0, r=0.05, sigma=0.2, T=1.0, n_steps=12, n_paths=2_048, seed=29, antithetic=True),
        dtype=torch.float64,
    )
    discount_factor = math.exp(-0.05 / 12.0)

    poly_price = lsmc_american_price(lambda value: american_put(value, K=100.0), paths, discount_factor, basis="polynomial", degree=2)
    lag_price = lsmc_american_price(lambda value: american_put(value, K=100.0), paths, discount_factor, basis="laguerre", degree=2)
    deg0_price = lsmc_american_price(lambda value: american_put(value, K=100.0), paths, discount_factor, basis="polynomial", degree=0)
    converted = lsmc_cashflows(
        lambda value: american_put(value.detach().cpu().numpy(), K=100.0),
        paths,
        discount_factor,
        basis="polynomial",
        degree=1,
    )

    assert math.isfinite(poly_price)
    assert math.isfinite(lag_price)
    assert math.isfinite(deg0_price)
    assert isinstance(converted, torch.Tensor)
    assert converted.device.type == paths.device.type


def test_mps_lsmc_backend_if_available() -> None:
    if get_device("mps").type != "mps":
        return
    paths = torch.as_tensor(
        simulate_gbm(S0=95.0, r=0.03, sigma=0.25, T=1.0, n_steps=10, n_paths=1_024, seed=31, antithetic=True),
        device=get_device("mps"),
        dtype=torch.float32,
    )
    price = lsmc_american_price(
        payoff_fn=lambda value: american_put(value, K=100.0),
        paths=paths,
        discount_factor=math.exp(-0.03 / 10.0),
        basis="laguerre",
        degree=2,
    )
    assert math.isfinite(price)
