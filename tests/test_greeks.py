from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from p5.config import P5Config
from p5.greeks import (
    likelihood_ratio_delta,
    likelihood_ratio_gamma,
    malliavin_delta,
    malliavin_vega,
    pathwise_delta,
    pathwise_vega,
)
from p5.models import simulate_gbm
from p5.payoffs import european_call
from p5.pricing import price_with_greeks


def _bs_terms(S0: float, K: float, r: float, sigma: float, T: float) -> tuple[float, float]:
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return d1, d2


def _bs_call_delta(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    d1, _ = _bs_terms(S0, K, r, sigma, T)
    return float(norm.cdf(d1))


def _bs_call_gamma(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    d1, _ = _bs_terms(S0, K, r, sigma, T)
    return float(norm.pdf(d1) / (S0 * sigma * math.sqrt(T)))


def _bs_call_vega(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    d1, _ = _bs_terms(S0, K, r, sigma, T)
    return float(S0 * norm.pdf(d1) * math.sqrt(T))


def _bs_digital_call_delta(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    _, d2 = _bs_terms(S0, K, r, sigma, T)
    return float(math.exp(-r * T) * norm.pdf(d2) / (S0 * sigma * math.sqrt(T)))


def _gbm_paths(
    n_paths: int,
    *,
    S0: float = 100.0,
    r: float = 0.05,
    sigma: float = 0.2,
    T: float = 1.0,
    seed: int = 7,
) -> np.ndarray:
    return simulate_gbm(S0=S0, r=r, sigma=sigma, T=T, n_steps=1, n_paths=n_paths, seed=seed, antithetic=True)


def _terminal_vol_sensitivities(paths: np.ndarray, S0: float, r: float, sigma: float, T: float) -> np.ndarray:
    w_t = (np.log(paths[:, -1] / S0) - (r - 0.5 * sigma**2) * T) / sigma
    terminal = paths[:, -1] * (w_t - sigma * T)
    sensitivities = np.zeros_like(paths)
    sensitivities[:, -1] = terminal
    return sensitivities


def test_pathwise_delta_matches_black_scholes_for_european_call() -> None:
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    paths = _gbm_paths(100_000, S0=S0, r=r, sigma=sigma, T=T, seed=11)
    payoff = lambda sample_paths: european_call(sample_paths, K=K, r=r, T=T)
    delta, stderr = pathwise_delta(paths, payoff, spot=S0, payoff_kind="call")
    assert abs(delta - _bs_call_delta(S0, K, r, sigma, T)) <= 0.01
    assert stderr > 0.0


def test_likelihood_ratio_delta_matches_black_scholes() -> None:
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    discount = math.exp(-r * T)
    paths = _gbm_paths(100_000, S0=S0, r=r, sigma=sigma, T=T, seed=13)
    payoff = lambda sample_paths: european_call(sample_paths, K=K, r=r, T=T)
    delta, _ = likelihood_ratio_delta(paths, payoff, S0, sigma, r, T, discount)
    assert abs(delta - _bs_call_delta(S0, K, r, sigma, T)) <= 0.02


def test_likelihood_ratio_delta_handles_digital_while_pathwise_rejects_discontinuous_payoff() -> None:
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    discount = math.exp(-r * T)
    paths = _gbm_paths(200_000, S0=S0, r=r, sigma=sigma, T=T, seed=17)
    digital = lambda sample_paths: discount * (sample_paths[:, -1] > K).astype(np.float64)
    lr_delta, lr_stderr = likelihood_ratio_delta(paths, digital, S0, sigma, r, T, discount)
    assert abs(lr_delta - _bs_digital_call_delta(S0, K, r, sigma, T)) <= 0.03
    assert lr_stderr > 0.0
    with pytest.raises(ValueError, match="Unsupported payoff_kind"):
        pathwise_delta(paths, digital, spot=S0, payoff_kind="digital")


def test_likelihood_ratio_gamma_matches_black_scholes() -> None:
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    discount = math.exp(-r * T)
    paths = _gbm_paths(200_000, S0=S0, r=r, sigma=sigma, T=T, seed=19)
    payoff = lambda sample_paths: european_call(sample_paths, K=K, r=r, T=T)
    gamma, _ = likelihood_ratio_gamma(paths, payoff, S0, sigma, r, T, discount)
    assert abs(gamma - _bs_call_gamma(S0, K, r, sigma, T)) <= 0.02


def test_malliavin_delta_matches_black_scholes() -> None:
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    discount = math.exp(-r * T)
    paths = _gbm_paths(120_000, S0=S0, r=r, sigma=sigma, T=T, seed=23)
    payoff = lambda sample_paths: european_call(sample_paths, K=K, r=r, T=T)
    delta, _ = malliavin_delta(paths, payoff, S0, sigma, T, discount)
    assert abs(delta - _bs_call_delta(S0, K, r, sigma, T)) <= 0.01


def test_malliavin_vega_matches_black_scholes() -> None:
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    discount = math.exp(-r * T)
    paths = _gbm_paths(200_000, S0=S0, r=r, sigma=sigma, T=T, seed=3)
    payoff = lambda sample_paths: european_call(sample_paths, K=K, r=r, T=T)
    vega, _ = malliavin_vega(paths, payoff, sigma, T, discount)
    assert abs(vega - _bs_call_vega(S0, K, r, sigma, T)) <= 0.05


def test_pathwise_vega_matches_common_random_number_finite_difference() -> None:
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    bump = 1e-3
    rng = np.random.default_rng(31)
    normals = rng.standard_normal((80_000, 1))

    def payoff(sample_paths: np.ndarray) -> np.ndarray:
        return european_call(sample_paths, K=K, r=r, T=T)

    base_paths = simulate_gbm(S0=S0, r=r, sigma=sigma, T=T, n_steps=1, n_paths=80_000, normals=normals)
    vol_sensitivities = _terminal_vol_sensitivities(base_paths, S0=S0, r=r, sigma=sigma, T=T)
    pathwise_value, _ = pathwise_vega(base_paths, vol_sensitivities, payoff, payoff_kind="call")

    bumped_up = simulate_gbm(S0=S0, r=r, sigma=sigma + bump, T=T, n_steps=1, n_paths=80_000, normals=normals)
    bumped_down = simulate_gbm(S0=S0, r=r, sigma=sigma - bump, T=T, n_steps=1, n_paths=80_000, normals=normals)
    fd_value = float((payoff(bumped_up).mean() - payoff(bumped_down).mean()) / (2.0 * bump))
    assert abs(pathwise_value - fd_value) <= 0.02


def test_input_validation_rejects_bad_shapes_and_bad_payoff_kind() -> None:
    payoff = lambda sample_paths: np.zeros(sample_paths.shape[0], dtype=np.float64)
    with pytest.raises(ValueError, match="paths must have shape"):
        pathwise_delta(np.ones(8), payoff, spot=100.0)
    with pytest.raises(ValueError, match="same shape as paths"):
        pathwise_vega(np.ones((4, 2)), np.ones((4, 3)), payoff)
    with pytest.raises(ValueError, match="Unsupported payoff_kind"):
        pathwise_delta(np.ones((4, 2)), payoff, spot=100.0, payoff_kind="barrier")


def test_standard_error_scales_like_inverse_sqrt_paths() -> None:
    S0 = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    K = 100.0
    payoff = lambda sample_paths: european_call(sample_paths, K=K, r=r, T=T)
    delta_small = pathwise_delta(_gbm_paths(25_000, S0=S0, r=r, sigma=sigma, T=T, seed=37), payoff, S0, "call")
    delta_large = pathwise_delta(_gbm_paths(100_000, S0=S0, r=r, sigma=sigma, T=T, seed=41), payoff, S0, "call")
    ratio = delta_small[1] / delta_large[1]
    assert delta_small[0] == pytest.approx(delta_large[0], abs=0.02)
    assert 1.7 <= ratio <= 2.3


def test_greek_estimators_do_not_mutate_paths_or_corrupt_base_price() -> None:
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    discount = math.exp(-r * T)
    paths = _gbm_paths(40_000, S0=S0, r=r, sigma=sigma, T=T, seed=43)
    vol_sensitivities = _terminal_vol_sensitivities(paths, S0=S0, r=r, sigma=sigma, T=T)
    payoff = lambda sample_paths: european_call(sample_paths, K=K, r=r, T=T)
    original_paths = paths.copy()
    original_sens = vol_sensitivities.copy()
    base_price = float(payoff(paths).mean())

    pathwise_delta(paths, payoff, S0, "call")
    pathwise_vega(paths, vol_sensitivities, payoff, "call")
    likelihood_ratio_delta(paths, payoff, S0, sigma, r, T, discount)
    likelihood_ratio_gamma(paths, payoff, S0, sigma, r, T, discount)
    malliavin_delta(paths, payoff, S0, sigma, T, discount)
    malliavin_vega(paths, payoff, sigma, T, discount)

    assert np.array_equal(paths, original_paths)
    assert np.array_equal(vol_sensitivities, original_sens)
    assert payoff(paths).mean() == pytest.approx(base_price)


def test_pathwise_delta_has_lower_standard_error_than_likelihood_ratio_for_call() -> None:
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    discount = math.exp(-r * T)
    paths = _gbm_paths(60_000, S0=S0, r=r, sigma=sigma, T=T, seed=47)
    payoff = lambda sample_paths: european_call(sample_paths, K=K, r=r, T=T)
    _, pathwise_stderr = pathwise_delta(paths, payoff, S0, "call")
    _, lr_stderr = likelihood_ratio_delta(paths, payoff, S0, sigma, r, T, discount)
    assert pathwise_stderr < lr_stderr


def test_price_with_greeks_pathwise_dispatch_returns_greek_bundle() -> None:
    config = P5Config()
    result = price_with_greeks(
        config,
        "gbm",
        "european_call",
        method="pathwise",
        greeks=["delta", "vega"],
        backend="cpu",
        n_paths=20_000,
        seed=53,
    )
    assert result["price"] > 0.0
    assert set(result["greeks"]) == {"delta", "vega"}
    assert result["greeks"]["delta"]["stderr"] is not None


def test_price_with_greeks_aad_dispatch_returns_first_order_greeks() -> None:
    config = P5Config()
    result = price_with_greeks(
        config,
        "gbm",
        "european_call",
        method="aad",
        greeks=["delta", "vega", "rho", "theta"],
        backend="cpu",
        n_paths=4_096,
        seed=59,
    )
    assert result["price"] > 0.0
    assert set(result["greeks"]) == {"delta", "vega", "rho", "theta"}
    assert all(result["greeks"][name]["stderr"] is None for name in result["greeks"])
