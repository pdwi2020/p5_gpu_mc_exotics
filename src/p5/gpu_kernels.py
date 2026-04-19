from __future__ import annotations

import inspect
import math
from typing import Any, Callable

import torch

from p5.models import ensure_bates_params, ensure_hhw_params


def get_device(prefer: str = "auto") -> torch.device:
    prefer = prefer.lower()
    if prefer == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
    return torch.device("cpu")


def gpu_simulate_gbm(
    S0: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int,
    device: torch.device,
    seed: int | None = None,
) -> torch.Tensor:
    if seed is not None:
        torch.manual_seed(seed)
    dt = T / n_steps
    drift = (r - 0.5 * sigma**2) * dt
    diffusion = sigma * math.sqrt(dt)
    z = torch.randn((n_paths, n_steps), device=device)
    log_increments = drift + diffusion * z
    log_paths = torch.cat(
        [
            torch.zeros((n_paths, 1), device=device, dtype=log_increments.dtype),
            torch.cumsum(log_increments, dim=1),
        ],
        dim=1,
    )
    return S0 * torch.exp(log_paths)


def _torch_dtype(device: torch.device) -> torch.dtype:
    return torch.float32 if device.type == "mps" else torch.float64


def _manual_seed(seed: int | None) -> None:
    if seed is not None:
        torch.manual_seed(seed)


def _antithetic_randn(
    n_paths: int,
    n_factors: int,
    device: torch.device,
    dtype: torch.dtype,
    antithetic: bool,
) -> torch.Tensor:
    if not antithetic:
        return torch.randn((n_paths, n_factors), device=device, dtype=dtype)
    half = (n_paths + 1) // 2
    base = torch.randn((half, n_factors), device=device, dtype=dtype)
    return torch.cat([base, -base], dim=0)[:n_paths]


def gpu_simulate_bates(
    params: Any,
    T: float,
    n_steps: int,
    n_paths: int,
    device: torch.device,
    seed: int | None = None,
    antithetic: bool = True,
) -> torch.Tensor:
    params = ensure_bates_params(params)
    _manual_seed(seed)
    dtype = _torch_dtype(device)
    dt = T / n_steps
    sqrt_dt = math.sqrt(dt)
    rho_orth = math.sqrt(max(1.0 - params.rho**2, 0.0))
    compensator = params.lambda_j * params.jump_compensator()

    log_paths = torch.empty((n_paths, n_steps + 1), device=device, dtype=dtype)
    log_paths[:, 0] = math.log(params.s0)
    variance = torch.full((n_paths,), max(params.v0, 0.0), device=device, dtype=dtype)
    poisson_rate = torch.full((n_paths,), params.lambda_j * dt, device="cpu", dtype=torch.float64)

    for step in range(n_steps):
        shocks = _antithetic_randn(n_paths, 2, device, dtype, antithetic)
        z_s = shocks[:, 0]
        z_v = params.rho * z_s + rho_orth * shocks[:, 1]
        v_pos = torch.clamp(variance, min=0.0)
        sqrt_v = torch.sqrt(v_pos)

        if params.lambda_j > 0.0:
            counts = torch.poisson(poisson_rate).to(device=device, dtype=dtype)
            jump_normals = torch.randn((n_paths,), device=device, dtype=dtype)
            jump_log = counts * params.mu_j + torch.sqrt(counts) * params.sigma_j * jump_normals
        else:
            jump_log = torch.zeros((n_paths,), device=device, dtype=dtype)

        log_paths[:, step + 1] = (
            log_paths[:, step]
            + (params.r - params.q - compensator - 0.5 * v_pos) * dt
            + sqrt_v * sqrt_dt * z_s
            + jump_log
        )
        variance = torch.clamp(
            variance + params.kappa * (params.theta - v_pos) * dt + params.sigma_v * sqrt_v * sqrt_dt * z_v,
            min=0.0,
        )

    return log_paths


def gpu_simulate_hhw(
    params: Any,
    T: float,
    n_steps: int,
    n_paths: int,
    device: torch.device,
    seed: int | None = None,
    antithetic: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    params = ensure_hhw_params(params)
    params.validate_correlation_matrix()
    _manual_seed(seed)
    dtype = _torch_dtype(device)
    dt = T / n_steps
    sqrt_dt = math.sqrt(dt)

    corr = torch.tensor(params.correlation_matrix(), device=device, dtype=dtype)
    chol = torch.linalg.cholesky(corr)
    log_paths = torch.empty((n_paths, n_steps + 1), device=device, dtype=dtype)
    r_paths = torch.empty((n_paths, n_steps + 1), device=device, dtype=dtype)
    log_paths[:, 0] = math.log(params.s0)
    initial_rate = params.initial_rate()
    r_paths[:, 0] = initial_rate
    variance = torch.full((n_paths,), max(params.v0, 0.0), device=device, dtype=dtype)
    short_rate = torch.full((n_paths,), initial_rate, device=device, dtype=dtype)

    for step in range(n_steps):
        shocks = _antithetic_randn(n_paths, 3, device, dtype, antithetic) @ chol.T
        z_s = shocks[:, 0]
        z_v = shocks[:, 1]
        z_r = shocks[:, 2]
        theta_r = float(params.theta_r_curve(step * dt))
        v_pos = torch.clamp(variance, min=0.0)
        sqrt_v = torch.sqrt(v_pos)

        log_paths[:, step + 1] = (
            log_paths[:, step]
            + (short_rate - params.q - 0.5 * v_pos) * dt
            + sqrt_v * sqrt_dt * z_s
        )
        variance = torch.clamp(
            variance + params.kappa * (params.theta_v - v_pos) * dt + params.sigma_v * sqrt_v * sqrt_dt * z_v,
            min=0.0,
        )
        short_rate = short_rate + (theta_r - params.a * short_rate) * dt + params.sigma_r * sqrt_dt * z_r
        r_paths[:, step + 1] = short_rate

    return log_paths, r_paths


def gpu_payoff_european_call(paths: torch.Tensor, K: float, r: float, T: float) -> torch.Tensor:
    return math.exp(-r * T) * torch.clamp(paths[:, -1] - K, min=0.0)


def _call_with_supported_kwargs(fn: Callable[..., Any], **kwargs: Any) -> Any:
    signature = inspect.signature(fn)
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if accepts_kwargs:
        return fn(**kwargs)
    filtered = {key: value for key, value in kwargs.items() if key in signature.parameters}
    return fn(**filtered)


def gpu_price(
    model_fn_gpu: Callable[..., torch.Tensor],
    payoff_fn_gpu: Callable[[torch.Tensor], torch.Tensor],
    n_paths: int,
    device: torch.device,
) -> tuple[float, float]:
    paths = _call_with_supported_kwargs(model_fn_gpu, n_paths=n_paths, device=device)
    payoffs = payoff_fn_gpu(paths)
    price = float(payoffs.mean().item())
    stderr = float(payoffs.std(unbiased=True).item() / math.sqrt(n_paths))
    return price, stderr
