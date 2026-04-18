from __future__ import annotations

import inspect
import math
from typing import Any, Callable

import torch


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
