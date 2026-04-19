from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BatesParams:
    s0: float
    r: float
    q: float
    kappa: float
    theta: float
    sigma_v: float
    rho: float
    v0: float
    lambda_j: float
    mu_j: float
    sigma_j: float

    def jump_compensator(self) -> float:
        return math.exp(self.mu_j + 0.5 * self.sigma_j**2) - 1.0

    def cir_feller_ratio(self) -> float:
        if abs(self.sigma_v) < 1e-14:
            return math.inf
        return 2.0 * self.kappa * self.theta / self.sigma_v**2

    def satisfies_cir_feller(self) -> bool:
        return self.cir_feller_ratio() >= 1.0

    def satisfies_bates_feller(self) -> bool:
        return self.satisfies_cir_feller()


def _maybe_scalar(value: np.ndarray, original_u: complex | np.ndarray | float) -> complex | np.ndarray:
    return complex(np.asarray(value).item()) if np.asarray(original_u).ndim == 0 else value


def _next_power_of_two(n_grid: int) -> int:
    return 1 << max(1, int(n_grid) - 1).bit_length()


def _integrated_deterministic_variance(v0: float, theta: float, kappa: float, T: float) -> float:
    if abs(kappa) < 1e-14:
        return v0 * T
    return theta * T + (v0 - theta) * (1.0 - math.exp(-kappa * T)) / kappa


def _carr_madan_call_price(
    characteristic_function,
    K: float,
    discount_factor: float,
    n_grid: int,
    alpha: float,
    eta: float = 0.25,
) -> float:
    if K <= 0.0:
        raise ValueError("Strike K must be positive")
    if alpha <= 0.0:
        raise ValueError("Carr-Madan damping alpha must be positive")

    n_fft = _next_power_of_two(n_grid)
    v = eta * np.arange(n_fft, dtype=np.float64)
    shifted = v - 1j * (alpha + 1.0)
    denominator = alpha**2 + alpha - v**2 + 1j * (2.0 * alpha + 1.0) * v
    psi = discount_factor * np.asarray(characteristic_function(shifted), dtype=np.complex128) / denominator

    lamb = 2.0 * math.pi / (n_fft * eta)
    b = 0.5 * n_fft * lamb
    log_strikes = -b + lamb * np.arange(n_fft, dtype=np.float64)
    weights = np.ones(n_fft, dtype=np.float64)
    weights[0] = 0.5
    fft_input = np.exp(1j * b * v) * psi * eta * weights
    call_grid = np.exp(-alpha * log_strikes) * np.real(np.fft.fft(fft_input)) / math.pi
    price = float(np.interp(math.log(K), log_strikes, call_grid))
    return max(price, 0.0)


def heston_characteristic_function(
    u: complex | np.ndarray | float,
    params: BatesParams,
    T: float,
) -> complex | np.ndarray:
    u_arr = np.asarray(u, dtype=np.complex128)
    if abs(params.sigma_v) < 1e-14:
        integrated_var = _integrated_deterministic_variance(params.v0, params.theta, params.kappa, T)
        mean = math.log(params.s0) + (params.r - params.q) * T - 0.5 * integrated_var
        value = np.exp(1j * u_arr * mean - 0.5 * integrated_var * u_arr * u_arr)
        return _maybe_scalar(value, u)

    iu = 1j * u_arr
    b = params.kappa - params.rho * params.sigma_v * iu
    d = np.sqrt(b * b + params.sigma_v**2 * (u_arr * u_arr + iu))
    d = np.where(np.real(d) < 0.0, -d, d)
    g = (b - d) / (b + d)
    exp_dt = np.exp(-d * T)
    log_term = np.log((1.0 - g * exp_dt) / (1.0 - g))
    C = iu * (math.log(params.s0) + (params.r - params.q) * T)
    C = C + (params.kappa * params.theta / params.sigma_v**2) * ((b - d) * T - 2.0 * log_term)
    D = ((b - d) / params.sigma_v**2) * ((1.0 - exp_dt) / (1.0 - g * exp_dt))
    value = np.exp(C + D * params.v0)
    return _maybe_scalar(value, u)


def bates_characteristic_function(
    u: complex | np.ndarray | float,
    params: BatesParams,
    T: float,
) -> complex | np.ndarray:
    """Return the Bates (1996) characteristic function for log S_T.

    The implementation follows Bates (1996), eq. 25: the Heston affine
    characteristic function is multiplied by the Merton compound-Poisson jump
    term. The jump compensator uses the risk-neutral drift convention described
    in Cont and Tankov (2003), section 11.
    """

    u_arr = np.asarray(u, dtype=np.complex128)
    base = np.asarray(heston_characteristic_function(u_arr, params, T), dtype=np.complex128)
    jump = np.exp(
        params.lambda_j
        * T
        * (
            np.exp(1j * u_arr * params.mu_j - 0.5 * params.sigma_j**2 * u_arr * u_arr)
            - 1.0
            - 1j * u_arr * params.jump_compensator()
        )
    )
    value = base * jump
    return _maybe_scalar(value, u)


def heston_european_call_price(
    K: float,
    params: BatesParams,
    T: float,
    n_grid: int = 4096,
    alpha: float = 1.5,
) -> float:
    discount = math.exp(-params.r * T)
    return _carr_madan_call_price(
        lambda u: heston_characteristic_function(u, params, T),
        K=K,
        discount_factor=discount,
        n_grid=n_grid,
        alpha=alpha,
    )


def bates_european_call_price(
    K: float,
    params: BatesParams,
    T: float,
    n_grid: int = 4096,
    alpha: float = 1.5,
) -> float:
    discount = math.exp(-params.r * T)
    return _carr_madan_call_price(
        lambda u: bates_characteristic_function(u, params, T),
        K=K,
        discount_factor=discount,
        n_grid=n_grid,
        alpha=alpha,
    )
