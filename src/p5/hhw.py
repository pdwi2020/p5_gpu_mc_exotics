from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from p5.bates import BatesParams, _carr_madan_call_price, heston_characteristic_function


def _zero_theta_curve(_: float) -> float:
    return 0.0


def flat_theta_r_curve(rate: float, a: float) -> Callable[[float], float]:
    level = a * rate if abs(a) >= 1e-14 else rate

    def _curve(_: float) -> float:
        return level

    return _curve


def _ou_loading(a: float, horizon: float) -> float:
    if abs(a) < 1e-14:
        return horizon
    return (1.0 - math.exp(-a * horizon)) / a


@dataclass(frozen=True)
class HHWParams:
    s0: float
    q: float
    kappa: float
    theta_v: float
    sigma_v: float
    rho_sv: float
    v0: float
    a: float
    sigma_r: float
    rho_sr: float
    rho_vr: float
    theta_r_curve: Callable[[float], float] = field(default=_zero_theta_curve, repr=False)

    def correlation_matrix(self) -> np.ndarray:
        return np.array(
            [
                [1.0, self.rho_sv, self.rho_sr],
                [self.rho_sv, 1.0, self.rho_vr],
                [self.rho_sr, self.rho_vr, 1.0],
            ],
            dtype=np.float64,
        )

    def validate_correlation_matrix(self) -> None:
        eigenvalues = np.linalg.eigvalsh(self.correlation_matrix())
        if np.min(eigenvalues) < -1e-10:
            raise ValueError("HHW correlation matrix must be positive semi-definite")

    def initial_rate(self) -> float:
        theta0 = float(self.theta_r_curve(0.0))
        return theta0 / self.a if abs(self.a) >= 1e-14 else theta0

    def mean_short_rate(self, T: float, n_grid: int = 512) -> float:
        r0 = self.initial_rate()
        if T <= 0.0:
            return r0
        times = np.linspace(0.0, T, n_grid + 1, dtype=np.float64)
        kernel = np.exp(-self.a * (T - times)) if abs(self.a) >= 1e-14 else np.ones_like(times)
        theta_vals = np.array([self.theta_r_curve(float(t)) for t in times], dtype=np.float64)
        mean = r0 * math.exp(-self.a * T) if abs(self.a) >= 1e-14 else r0
        return float(mean + np.trapezoid(kernel * theta_vals, times))

    def mean_rate_integral(self, T: float, n_grid: int = 512) -> float:
        r0 = self.initial_rate()
        if T <= 0.0:
            return 0.0
        times = np.linspace(0.0, T, n_grid + 1, dtype=np.float64)
        loadings = np.array([_ou_loading(self.a, T - float(t)) for t in times], dtype=np.float64)
        theta_vals = np.array([self.theta_r_curve(float(t)) for t in times], dtype=np.float64)
        return float(r0 * _ou_loading(self.a, T) + np.trapezoid(loadings * theta_vals, times))

    def variance_rate_integral(self, T: float) -> float:
        if T <= 0.0 or abs(self.sigma_r) < 1e-14:
            return 0.0
        if abs(self.a) < 1e-14:
            return self.sigma_r**2 * T**3 / 3.0
        return self.sigma_r**2 * (
            T
            - 2.0 * _ou_loading(self.a, T)
            + 0.5 * _ou_loading(2.0 * self.a, T)
        ) / self.a**2

    def zero_coupon_bond(self, T: float) -> float:
        mean_integral = self.mean_rate_integral(T)
        variance = self.variance_rate_integral(T)
        return math.exp(-mean_integral + 0.5 * variance)


def _expected_variance_path(params: HHWParams, times: np.ndarray) -> np.ndarray:
    if abs(params.kappa) < 1e-14:
        return np.full_like(times, params.v0)
    return params.theta_v + (params.v0 - params.theta_v) * np.exp(-params.kappa * times)


def _rate_spot_covariance(params: HHWParams, T: float, n_grid: int = 256) -> float:
    if T <= 0.0 or abs(params.sigma_r) < 1e-14 or abs(params.rho_sr) < 1e-14:
        return 0.0
    times = np.linspace(0.0, T, n_grid + 1, dtype=np.float64)
    loadings = np.array([_ou_loading(params.a, T - float(t)) for t in times], dtype=np.float64)
    mean_variance = np.clip(_expected_variance_path(params, times), 0.0, None)
    return float(params.sigma_r * params.rho_sr * np.trapezoid(loadings * np.sqrt(mean_variance), times))


def hhw_characteristic_function(
    u: complex | np.ndarray | float,
    params: HHWParams,
    T: float,
) -> complex | np.ndarray:
    """Return a first-order HHW log-price characteristic function.

    The implementation follows the hybrid Heston-Hull-White decomposition in
    Grzelak and Oosterlee (2011), using a pragmatic first-order factorization:
    a Heston characteristic function with the mean short-rate integral, plus a
    Gaussian correction for the Hull-White rate integral and the asset-rate
    covariance. This correction is exact when `sigma_r = 0` and in the
    deterministic-variance limit; `rho_vr` remains fully active in Monte Carlo
    simulation but is not fed back into this closed-form approximation.
    """

    params.validate_correlation_matrix()
    u_arr = np.asarray(u, dtype=np.complex128)
    mean_integral = params.mean_rate_integral(T)
    effective_rate = mean_integral / T if T > 0.0 else params.initial_rate()
    heston_params = BatesParams(
        s0=params.s0,
        r=effective_rate,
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
    base = np.asarray(heston_characteristic_function(u_arr, heston_params, T), dtype=np.complex128)
    mean_shift = mean_integral - effective_rate * T
    variance_shift = params.variance_rate_integral(T) + 2.0 * _rate_spot_covariance(params, T)
    value = base * np.exp(1j * u_arr * mean_shift - 0.5 * variance_shift * u_arr * u_arr)
    return complex(np.asarray(value).item()) if np.asarray(u).ndim == 0 else value


def hhw_european_call_price(
    K: float,
    params: HHWParams,
    T: float,
    n_grid: int = 4096,
) -> float:
    return _carr_madan_call_price(
        lambda u: hhw_characteristic_function(u, params, T),
        K=K,
        discount_factor=params.zero_coupon_bond(T),
        n_grid=n_grid,
        alpha=1.5,
    )
