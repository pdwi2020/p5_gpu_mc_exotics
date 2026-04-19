from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm, poisson, qmc

from p5.aad import aad_price_and_greeks, build_differentiable_gbm_pricer
from p5.bates import BatesParams, bates_european_call_price, heston_european_call_price
from p5.config import BackendName, MethodName, ModelName, P5Config, PayoffName
from p5.greeks import (
    likelihood_ratio_delta,
    likelihood_ratio_gamma,
    malliavin_delta,
    malliavin_vega,
    pathwise_delta,
    pathwise_vega,
)
from p5.gpu_kernels import get_device, gpu_simulate_bates, gpu_simulate_hhw
from p5.hhw import HHWParams, hhw_european_call_price
from p5.lsmc import lsmc_cashflows
from p5.mc_mlmc import MLMCPricer
from p5.models import make_model_params, normalize_model_name, simulate_bates, simulate_gbm, simulate_heston
from p5.payoffs import (
    american_call,
    american_put,
    asian_arithmetic_call,
    asian_geometric_call,
    barrier_down_in_put,
    barrier_up_out_call,
    european_call,
    european_put,
    lookback_fixed_call,
)


CPU_PAYOFFS = {
    "european_call": european_call,
    "european_put": european_put,
    "barrier_up_out_call": barrier_up_out_call,
    "barrier_down_in_put": barrier_down_in_put,
    "asian_arithmetic_call": asian_arithmetic_call,
    "asian_geometric_call": asian_geometric_call,
    "lookback_fixed_call": lookback_fixed_call,
}

CONVERGENCE_PAYOFFS: list[PayoffName] = [
    "european_call",
    "asian_geometric_call",
    "barrier_up_out_call",
]
AMERICAN_PAYOFFS: set[PayoffName] = {"american_call", "american_put"}
PATHWISE_PAYOFF_KINDS: dict[PayoffName, str] = {
    "european_call": "call",
    "european_put": "put",
    "asian_arithmetic_call": "asian_call",
    "asian_geometric_call": "geometric_asian_call",
    "lookback_fixed_call": "lookback_call",
}


@dataclass
class PriceResult:
    price: float
    stderr: float
    elapsed: float
    effective_paths: int
    metadata: dict[str, Any]


def backend_available(backend: BackendName) -> bool:
    device = get_device(backend)
    return device.type == backend or (backend == "cpu" and device.type == "cpu")


def available_backends(backends: list[BackendName]) -> list[BackendName]:
    return [backend for backend in backends if backend_available(backend)]


def require_local_backends(config: P5Config) -> list[BackendName]:
    backends = available_backends(config.benchmark.local_backends)
    if config.benchmark.require_local_mps and "mps" not in backends:
        raise RuntimeError("Local run requires MPS but it is not available on this machine")
    return backends


def require_cuda_backends(config: P5Config) -> list[BackendName]:
    backends = available_backends(config.benchmark.cuda_backends)
    if config.benchmark.require_cuda_artifact and "cuda" not in backends:
        raise RuntimeError("CUDA benchmark requested but CUDA is not available in this environment")
    return backends


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _torch_manual_seed(seed: int | None) -> None:
    if seed is not None:
        torch.manual_seed(seed)


def _torch_dtype(device: torch.device) -> torch.dtype:
    return torch.float32 if device.type == "mps" else torch.float64


def _torch_antithetic(shape: tuple[int, ...], device: torch.device, seed: int | None, antithetic: bool) -> torch.Tensor:
    dtype = _torch_dtype(device)
    _torch_manual_seed(seed)
    if not antithetic:
        return torch.randn(shape, device=device, dtype=dtype)
    half = (shape[0] + 1) // 2
    base = torch.randn((half, *shape[1:]), device=device, dtype=dtype)
    return torch.cat([base, -base], dim=0)[: shape[0]]


def _numpy_antithetic(shape: tuple[int, ...], seed: int | None, antithetic: bool) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if not antithetic:
        return rng.standard_normal(shape).astype(np.float64)
    half = (shape[0] + 1) // 2
    base = rng.standard_normal((half, *shape[1:])).astype(np.float64)
    return np.concatenate([base, -base], axis=0)[: shape[0]]


def build_model_params(config: P5Config, model_name: ModelName) -> dict[str, float | int]:
    simulation = config.simulation.model_dump()
    if model_name == "gbm":
        return {**simulation, **config.models.gbm.model_dump()}
    if model_name == "heston":
        return {**simulation, **config.models.heston.model_dump()}
    if model_name == "bates":
        return {**simulation, **config.models.bates.model_dump()}
    raise ValueError(f"Unsupported model {model_name}")


def build_payoff_params(config: P5Config, payoff_name: PayoffName) -> dict[str, float]:
    params = {
        "K": float(config.simulation.K),
        "r": float(config.simulation.r),
        "T": float(config.simulation.T),
    }
    if payoff_name in {"barrier_up_out_call", "barrier_down_in_put"}:
        params["H"] = float(config.payoffs.barrier_H)
    return params


def _american_payoff_fn(payoff_name: PayoffName) -> Any:
    if payoff_name == "american_put":
        return american_put
    if payoff_name == "american_call":
        return american_call
    raise ValueError(f"Unsupported American payoff {payoff_name}")


def _is_supported_pricing_combo(method_name: MethodName | str, payoff_name: PayoffName) -> bool:
    if payoff_name in AMERICAN_PAYOFFS:
        return method_name == "lsmc"
    return method_name != "lsmc"


def _extract_cpu_paths(output: Any) -> np.ndarray:
    if isinstance(output, tuple):
        return np.asarray(output[0], dtype=np.float64)
    return np.asarray(output, dtype=np.float64)


def simulate_paths_cpu(
    model_name: ModelName,
    model_params: dict[str, float | int],
    n_paths: int,
    seed: int | None,
    antithetic: bool = False,
    normals: np.ndarray | None = None,
    jump_log_returns: np.ndarray | None = None,
) -> np.ndarray:
    if model_name == "gbm":
        return simulate_gbm(
            S0=float(model_params["S0"]),
            r=float(model_params["r"]),
            sigma=float(model_params["sigma"]),
            T=float(model_params["T"]),
            n_steps=int(model_params["n_steps"]),
            n_paths=n_paths,
            seed=seed,
            normals=normals,
            antithetic=antithetic,
        )
    if model_name == "heston":
        output = simulate_heston(
            S0=float(model_params["S0"]),
            v0=float(model_params["v0"]),
            r=float(model_params["r"]),
            kappa=float(model_params["kappa"]),
            theta=float(model_params["theta"]),
            xi=float(model_params["xi"]),
            rho=float(model_params["rho"]),
            T=float(model_params["T"]),
            n_steps=int(model_params["n_steps"]),
            n_paths=n_paths,
            seed=seed,
            normals=normals,
            antithetic=antithetic,
        )
        return _extract_cpu_paths(output)
    if model_name == "bates":
        return simulate_bates(
            S0=float(model_params["S0"]),
            v0=float(model_params["v0"]),
            r=float(model_params["r"]),
            kappa=float(model_params["kappa"]),
            theta=float(model_params["theta"]),
            xi=float(model_params["xi"]),
            rho=float(model_params["rho"]),
            lambda_j=float(model_params["lambda_j"]),
            mu_j=float(model_params["mu_j"]),
            sigma_j=float(model_params["sigma_j"]),
            T=float(model_params["T"]),
            n_steps=int(model_params["n_steps"]),
            n_paths=n_paths,
            seed=seed,
            normals=normals,
            jump_log_returns=jump_log_returns,
            antithetic=antithetic,
        )
    raise ValueError(f"Unsupported model {model_name}")


def payoff_cpu(payoff_name: PayoffName, paths: np.ndarray, payoff_params: dict[str, float]) -> np.ndarray:
    payoff_fn = CPU_PAYOFFS[payoff_name]
    return np.asarray(payoff_fn(paths, **payoff_params), dtype=np.float64)


def simulate_paths_torch(
    model_name: ModelName,
    model_params: dict[str, float | int],
    n_paths: int,
    device: torch.device,
    seed: int | None,
    antithetic: bool = False,
    normals: torch.Tensor | None = None,
    jump_log_returns: torch.Tensor | None = None,
) -> torch.Tensor:
    dtype = _torch_dtype(device)
    S0 = float(model_params["S0"])
    r = float(model_params["r"])
    T = float(model_params["T"])
    n_steps = int(model_params["n_steps"])
    dt = T / n_steps
    sqrt_dt = math.sqrt(dt)

    if model_name == "gbm":
        sigma = float(model_params["sigma"])
        z = normals if normals is not None else _torch_antithetic((n_paths, n_steps), device, seed, antithetic)
        z = z.to(device=device, dtype=dtype)
        growth = torch.exp((r - 0.5 * sigma**2) * dt + sigma * sqrt_dt * z)
        paths = torch.empty((n_paths, n_steps + 1), device=device, dtype=dtype)
        paths[:, 0] = S0
        paths[:, 1:] = S0 * torch.cumprod(growth, dim=1)
        return paths

    z = normals if normals is not None else _torch_antithetic((n_paths, n_steps, 2), device, seed, antithetic)
    z = z.to(device=device, dtype=dtype)
    z_s = z[:, :, 0]
    rho = float(model_params["rho"])
    z_v = rho * z_s + math.sqrt(max(1.0 - rho**2, 0.0)) * z[:, :, 1]

    kappa = float(model_params["kappa"])
    theta = float(model_params["theta"])
    xi = float(model_params["xi"])
    v0 = float(model_params["v0"])

    s = torch.empty((n_paths, n_steps + 1), device=device, dtype=dtype)
    v = torch.empty((n_paths, n_steps + 1), device=device, dtype=dtype)
    s[:, 0] = S0
    v[:, 0] = max(v0, 0.0)

    if model_name == "bates":
        if jump_log_returns is None:
            _torch_manual_seed(None if seed is None else seed + 10_003)
            rate = float(model_params["lambda_j"]) * dt
            poisson_rate = torch.full((n_paths, n_steps), rate, dtype=dtype)
            counts = torch.poisson(poisson_rate).to(device)
            jump_normals = torch.randn((n_paths, n_steps), device=device, dtype=dtype)
            jump_log_returns = counts * float(model_params["mu_j"]) + counts.sqrt() * float(model_params["sigma_j"]) * jump_normals
        jump_log_returns = jump_log_returns.to(device=device, dtype=dtype)
        compensator = float(model_params["lambda_j"]) * (
            math.exp(float(model_params["mu_j"]) + 0.5 * float(model_params["sigma_j"]) ** 2) - 1.0
        )
    else:
        jump_log_returns = torch.zeros((n_paths, n_steps), device=device, dtype=dtype)
        compensator = 0.0

    for step in range(n_steps):
        v_pos = torch.clamp(v[:, step], min=0.0)
        s[:, step + 1] = s[:, step] * torch.exp(
            (r - compensator - 0.5 * v_pos) * dt + torch.sqrt(v_pos) * sqrt_dt * z_s[:, step] + jump_log_returns[:, step]
        )
        v_next = v[:, step] + kappa * (theta - v_pos) * dt + xi * torch.sqrt(v_pos) * sqrt_dt * z_v[:, step]
        v[:, step + 1] = torch.clamp(v_next, min=0.0)

    return s


def _torch_param(value: float | torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=reference.device, dtype=reference.dtype)
    return torch.tensor(float(value), device=reference.device, dtype=reference.dtype)


def payoff_torch_raw(payoff_name: PayoffName, paths: torch.Tensor, payoff_params: dict[str, float | torch.Tensor]) -> torch.Tensor:
    K = _torch_param(payoff_params["K"], paths)
    if payoff_name == "european_call":
        payoff = torch.clamp(paths[:, -1] - K, min=0.0)
    elif payoff_name == "european_put":
        payoff = torch.clamp(K - paths[:, -1], min=0.0)
    elif payoff_name == "barrier_up_out_call":
        H = _torch_param(payoff_params["H"], paths)
        vanilla = torch.clamp(paths[:, -1] - K, min=0.0)
        payoff = torch.where((paths >= H).any(dim=1), torch.zeros_like(vanilla), vanilla)
    elif payoff_name == "barrier_down_in_put":
        H = _torch_param(payoff_params["H"], paths)
        vanilla = torch.clamp(K - paths[:, -1], min=0.0)
        payoff = torch.where((paths <= H).any(dim=1), vanilla, torch.zeros_like(vanilla))
    elif payoff_name == "asian_arithmetic_call":
        payoff = torch.clamp(paths[:, 1:].mean(dim=1) - K, min=0.0)
    elif payoff_name == "asian_geometric_call":
        geo_avg = torch.exp(torch.log(torch.clamp(paths[:, 1:], min=1e-12)).mean(dim=1))
        payoff = torch.clamp(geo_avg - K, min=0.0)
    elif payoff_name == "lookback_fixed_call":
        payoff = torch.clamp(paths.max(dim=1).values - K, min=0.0)
    else:
        raise ValueError(f"Unsupported payoff {payoff_name}")
    return payoff


def payoff_torch(payoff_name: PayoffName, paths: torch.Tensor, payoff_params: dict[str, float]) -> torch.Tensor:
    r = float(payoff_params["r"])
    T = float(payoff_params["T"])
    discount = math.exp(-r * T)
    payoff = payoff_torch_raw(payoff_name, paths, payoff_params)
    return discount * payoff


def _gbm_vol_sensitivities(paths: np.ndarray, spot: float, sigma: float, r: float, T: float) -> np.ndarray:
    times = np.linspace(0.0, T, paths.shape[1], dtype=np.float64)
    brownian = (np.log(np.clip(paths / spot, 1e-12, None)) - (r - 0.5 * sigma**2) * times) / sigma
    return paths * (brownian - sigma * times)


def _simulate_paths_for_greeks(
    config: P5Config,
    model_name: ModelName,
    n_paths: int,
    seed: int,
    backend: BackendName,
) -> np.ndarray:
    model_params = build_model_params(config, model_name)
    if backend == "cpu":
        return simulate_paths_cpu(
            model_name,
            model_params,
            n_paths=n_paths,
            seed=seed,
            antithetic=config.methods.standard_mc.use_antithetic,
        )
    device = get_device(backend)
    tensor_paths = simulate_paths_torch(
        model_name,
        model_params,
        n_paths=n_paths,
        device=device,
        seed=seed,
        antithetic=config.methods.standard_mc.use_antithetic,
    )
    return tensor_paths.detach().cpu().numpy().astype(np.float64)


def _default_greeks_for_method(method: str) -> list[str]:
    normalized = method.lower()
    if normalized == "aad":
        return ["delta", "vega", "rho", "theta"]
    if normalized == "pathwise":
        return ["delta", "vega"]
    if normalized == "lr":
        return ["delta", "gamma"]
    if normalized == "malliavin":
        return ["delta", "vega"]
    raise ValueError(f"Unsupported greek estimation method '{method}'")


def _aad_payoff_params(config: P5Config, payoff_name: PayoffName) -> dict[str, float]:
    params = {
        "K": float(config.simulation.K),
        "r": float(config.simulation.r),
        "T": float(config.simulation.T),
    }
    if payoff_name in {"barrier_up_out_call", "barrier_down_in_put"}:
        params["H"] = float(config.payoffs.barrier_H)
    return params


def _standard_normal_from_uniform_numpy(uniforms: np.ndarray) -> np.ndarray:
    clipped = np.clip(uniforms, 1e-12, 1.0 - 1e-12)
    return norm.ppf(clipped)


def _standard_normal_from_uniform_torch(uniforms: torch.Tensor) -> torch.Tensor:
    clipped = torch.clamp(uniforms, 1e-7, 1.0 - 1e-7)
    return math.sqrt(2.0) * torch.erfinv(2.0 * clipped - 1.0)


def _bridge_schedule(n_steps: int) -> list[tuple[int, int, int]]:
    pending: list[tuple[int, int]] = [(0, n_steps)]
    scheduled: list[tuple[int, int, int]] = []
    seen = {0, n_steps}
    while pending:
        left, right = pending.pop(0)
        mid = (left + right) // 2
        if mid in seen or mid == left or mid == right:
            continue
        scheduled.append((left, mid, right))
        seen.add(mid)
        pending.append((left, mid))
        pending.append((mid, right))
    for mid in range(1, n_steps):
        if mid in seen:
            continue
        left = max(idx for idx in seen if idx < mid)
        right = min(idx for idx in seen if idx > mid)
        scheduled.append((left, mid, right))
        seen.add(mid)
    return scheduled


def _brownian_bridge_numpy(normals: np.ndarray, T: float) -> np.ndarray:
    n_paths, n_steps = normals.shape
    times = np.linspace(0.0, T, n_steps + 1)
    bridge = np.zeros((n_paths, n_steps + 1), dtype=np.float64)
    bridge[:, -1] = math.sqrt(T) * normals[:, 0]
    idx = 1
    for left, mid, right in _bridge_schedule(n_steps):
        t_left, t_mid, t_right = times[left], times[mid], times[right]
        mean = ((t_right - t_mid) / (t_right - t_left)) * bridge[:, left] + ((t_mid - t_left) / (t_right - t_left)) * bridge[:, right]
        variance = (t_mid - t_left) * (t_right - t_mid) / (t_right - t_left)
        bridge[:, mid] = mean + math.sqrt(max(variance, 0.0)) * normals[:, idx]
        idx += 1
    increments = np.diff(bridge, axis=1) / math.sqrt(T / n_steps)
    return increments


def _brownian_bridge_torch(normals: torch.Tensor, T: float) -> torch.Tensor:
    n_paths, n_steps = normals.shape
    device = normals.device
    dtype = normals.dtype
    times = torch.linspace(0.0, T, steps=n_steps + 1, device=device, dtype=dtype)
    bridge = torch.zeros((n_paths, n_steps + 1), device=device, dtype=dtype)
    bridge[:, -1] = math.sqrt(T) * normals[:, 0]
    idx = 1
    for left, mid, right in _bridge_schedule(n_steps):
        t_left, t_mid, t_right = times[left], times[mid], times[right]
        mean = ((t_right - t_mid) / (t_right - t_left)) * bridge[:, left] + ((t_mid - t_left) / (t_right - t_left)) * bridge[:, right]
        variance = (t_mid - t_left) * (t_right - t_mid) / (t_right - t_left)
        bridge[:, mid] = mean + torch.sqrt(torch.clamp(variance, min=0.0)) * normals[:, idx]
        idx += 1
    increments = torch.diff(bridge, dim=1) / math.sqrt(T / n_steps)
    return increments


def _sobol_uniform_numpy(n_paths: int, n_dims: int, seed: int, scramble: bool) -> np.ndarray:
    engine = qmc.Sobol(d=n_dims, scramble=scramble, seed=seed)
    return engine.random(n_paths)


def _sobol_uniform_torch(n_paths: int, n_dims: int, seed: int, scramble: bool, device: torch.device) -> torch.Tensor:
    dtype = _torch_dtype(device)
    engine = torch.quasirandom.SobolEngine(dimension=n_dims, scramble=scramble, seed=seed)
    return engine.draw(n_paths, dtype=dtype).to(device)


def _poisson_ppf_torch(uniforms: torch.Tensor, rate: float, max_k: int = 20) -> torch.Tensor:
    lam = torch.full_like(uniforms, rate, dtype=uniforms.dtype)
    prob = torch.exp(-lam)
    cdf = prob.clone()
    counts = torch.zeros_like(uniforms, dtype=torch.int64)
    done = uniforms <= cdf
    for k in range(1, max_k + 1):
        prob = prob * lam / k
        cdf = cdf + prob
        update = (~done) & (uniforms <= cdf)
        counts = torch.where(update, torch.full_like(counts, k), counts)
        done = done | update
    counts = torch.where(done, counts, torch.full_like(counts, max_k))
    return counts


def _brownian_factor_count(model_name: ModelName) -> int:
    return 1 if model_name == "gbm" else 2


def qmc_inputs_cpu(
    config: P5Config,
    model_name: ModelName,
    n_paths: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    n_steps = config.simulation.n_steps
    factors = _brownian_factor_count(model_name)
    extra_dims = 2 * n_steps if model_name == "bates" else 0
    uniforms = _sobol_uniform_numpy(
        n_paths=n_paths,
        n_dims=n_steps * factors + extra_dims,
        seed=seed,
        scramble=config.methods.qmc.scramble,
    )

    brownian = uniforms[:, : n_steps * factors].reshape(n_paths, factors, n_steps)
    normals = _standard_normal_from_uniform_numpy(brownian)
    if config.methods.qmc.use_brownian_bridge:
        bridged = [_brownian_bridge_numpy(normals[:, factor, :], config.simulation.T) for factor in range(factors)]
    else:
        bridged = [normals[:, factor, :] for factor in range(factors)]

    if model_name == "gbm":
        brownian_output = bridged[0]
    else:
        brownian_output = np.stack(bridged, axis=2)

    jump_log = None
    if model_name == "bates":
        start = n_steps * factors
        counts_u = uniforms[:, start : start + n_steps]
        jump_u = uniforms[:, start + n_steps : start + 2 * n_steps]
        rate = float(config.models.bates.lambda_j) * config.simulation.T / n_steps
        counts = poisson.ppf(np.clip(counts_u, 1e-12, 1.0 - 1e-12), mu=rate).astype(np.float64)
        jump_normals = _standard_normal_from_uniform_numpy(jump_u)
        jump_log = counts * float(config.models.bates.mu_j) + np.sqrt(counts) * float(config.models.bates.sigma_j) * jump_normals
    return np.asarray(brownian_output, dtype=np.float64), jump_log


def qmc_inputs_torch(
    config: P5Config,
    model_name: ModelName,
    n_paths: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n_steps = config.simulation.n_steps
    factors = _brownian_factor_count(model_name)
    extra_dims = 2 * n_steps if model_name == "bates" else 0
    uniforms = _sobol_uniform_torch(
        n_paths=n_paths,
        n_dims=n_steps * factors + extra_dims,
        seed=seed,
        scramble=config.methods.qmc.scramble,
        device=device,
    )
    brownian = uniforms[:, : n_steps * factors].reshape(n_paths, factors, n_steps)
    normals = _standard_normal_from_uniform_torch(brownian)
    if config.methods.qmc.use_brownian_bridge:
        bridged = [_brownian_bridge_torch(normals[:, factor, :], config.simulation.T) for factor in range(factors)]
    else:
        bridged = [normals[:, factor, :] for factor in range(factors)]
    if model_name == "gbm":
        brownian_output = bridged[0]
    else:
        brownian_output = torch.stack(bridged, dim=2)

    jump_log = None
    if model_name == "bates":
        start = n_steps * factors
        counts_u = uniforms[:, start : start + n_steps]
        jump_u = uniforms[:, start + n_steps : start + 2 * n_steps]
        rate = float(config.models.bates.lambda_j) * config.simulation.T / n_steps
        counts = _poisson_ppf_torch(counts_u, rate).to(dtype=uniforms.dtype)
        jump_normals = _standard_normal_from_uniform_torch(jump_u)
        jump_log = counts * float(config.models.bates.mu_j) + torch.sqrt(counts) * float(config.models.bates.sigma_j) * jump_normals
    return brownian_output.to(dtype=uniforms.dtype), jump_log


def _bs_call_price(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    if sigma <= 0.0 or T <= 0.0:
        return max(S0 - K * math.exp(-r * T), 0.0)
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S0 * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)


def _control_price_estimate_cpu(
    config: P5Config,
    model_name: ModelName,
    model_params: dict[str, float | int],
    n_paths: int,
    seed: int,
) -> float:
    if model_name == "gbm":
        return _bs_call_price(
            S0=float(config.simulation.S0),
            K=float(config.simulation.K),
            r=float(config.simulation.r),
            sigma=float(config.models.gbm.sigma),
            T=float(config.simulation.T),
        )
    paths = simulate_paths_cpu(model_name, model_params, n_paths=n_paths, seed=seed, antithetic=True)
    payoffs = payoff_cpu("european_call", paths, build_payoff_params(config, "european_call"))
    return float(payoffs.mean())


def _control_price_estimate_torch(
    config: P5Config,
    model_name: ModelName,
    model_params: dict[str, float | int],
    n_paths: int,
    seed: int,
    device: torch.device,
) -> float:
    if model_name == "gbm":
        return _bs_call_price(
            S0=float(config.simulation.S0),
            K=float(config.simulation.K),
            r=float(config.simulation.r),
            sigma=float(config.models.gbm.sigma),
            T=float(config.simulation.T),
        )
    paths = simulate_paths_torch(model_name, model_params, n_paths=n_paths, device=device, seed=seed, antithetic=True)
    payoffs = payoff_torch("european_call", paths, build_payoff_params(config, "european_call"))
    return float(payoffs.mean().item())


def price_standard_mc_cpu(config: P5Config, model_name: ModelName, payoff_name: PayoffName, n_paths: int, seed: int) -> PriceResult:
    model_params = build_model_params(config, model_name)
    payoff_params = build_payoff_params(config, payoff_name)
    start = time.perf_counter()
    paths = simulate_paths_cpu(
        model_name,
        model_params,
        n_paths=n_paths,
        seed=seed,
        antithetic=config.methods.standard_mc.use_antithetic,
    )
    payoffs = payoff_cpu(payoff_name, paths, payoff_params)
    if payoff_name not in {"european_call", "european_put"} and config.methods.standard_mc.use_control_variate:
        control = payoff_cpu("european_call", paths, build_payoff_params(config, "european_call"))
        control_true = _control_price_estimate_cpu(
            config,
            model_name,
            model_params,
            n_paths=min(max(512, n_paths // 2), 4096),
            seed=seed + 17_003,
        )
        variance = float(np.var(control, ddof=1))
        beta = 0.0 if variance == 0.0 else float(np.cov(payoffs, control, ddof=1)[0, 1] / variance)
        payoffs = payoffs - beta * (control - control_true)
    elapsed = time.perf_counter() - start
    stderr = float(np.std(payoffs, ddof=1) / math.sqrt(len(payoffs)))
    return PriceResult(float(np.mean(payoffs)), stderr, elapsed, n_paths, {})


def price_standard_mc_torch(
    config: P5Config,
    model_name: ModelName,
    payoff_name: PayoffName,
    n_paths: int,
    seed: int,
    backend: BackendName,
) -> PriceResult:
    device = get_device(backend)
    model_params = build_model_params(config, model_name)
    payoff_params = build_payoff_params(config, payoff_name)
    sync_device(device)
    start = time.perf_counter()
    paths = simulate_paths_torch(
        model_name,
        model_params,
        n_paths=n_paths,
        device=device,
        seed=seed,
        antithetic=config.methods.standard_mc.use_antithetic,
    )
    payoffs = payoff_torch(payoff_name, paths, payoff_params)
    if payoff_name not in {"european_call", "european_put"} and config.methods.standard_mc.use_control_variate:
        control = payoff_torch("european_call", paths, build_payoff_params(config, "european_call"))
        control_true = _control_price_estimate_torch(
            config,
            model_name,
            model_params,
            n_paths=min(max(512, n_paths // 2), 4096),
            seed=seed + 17_003,
            device=device,
        )
        centered_control = control - control.mean()
        variance = float((centered_control.pow(2).sum() / max(len(control) - 1, 1)).item())
        if variance > 0.0:
            cov = float((((payoffs - payoffs.mean()) * centered_control).sum() / max(len(control) - 1, 1)).item())
            beta = cov / variance
            payoffs = payoffs - beta * (control - control_true)
    sync_device(device)
    elapsed = time.perf_counter() - start
    stderr = float((payoffs.std(unbiased=True) / math.sqrt(len(payoffs))).item())
    return PriceResult(float(payoffs.mean().item()), stderr, elapsed, n_paths, {})


def price_qmc_cpu(config: P5Config, model_name: ModelName, payoff_name: PayoffName, n_paths: int, seed: int) -> PriceResult:
    model_params = build_model_params(config, model_name)
    payoff_params = build_payoff_params(config, payoff_name)
    normals, jumps = qmc_inputs_cpu(config, model_name, n_paths=n_paths, seed=seed)
    start = time.perf_counter()
    paths = simulate_paths_cpu(
        model_name,
        model_params,
        n_paths=n_paths,
        seed=None,
        antithetic=False,
        normals=normals,
        jump_log_returns=jumps,
    )
    payoffs = payoff_cpu(payoff_name, paths, payoff_params)
    elapsed = time.perf_counter() - start
    stderr = float(np.std(payoffs, ddof=1) / math.sqrt(len(payoffs)))
    return PriceResult(float(np.mean(payoffs)), stderr, elapsed, n_paths, {"qmc_driver": "sobol"})


def price_qmc_torch(
    config: P5Config,
    model_name: ModelName,
    payoff_name: PayoffName,
    n_paths: int,
    seed: int,
    backend: BackendName,
) -> PriceResult:
    device = get_device(backend)
    model_params = build_model_params(config, model_name)
    payoff_params = build_payoff_params(config, payoff_name)
    normals, jumps = qmc_inputs_torch(config, model_name, n_paths=n_paths, seed=seed, device=device)
    sync_device(device)
    start = time.perf_counter()
    paths = simulate_paths_torch(
        model_name,
        model_params,
        n_paths=n_paths,
        device=device,
        seed=None,
        antithetic=False,
        normals=normals,
        jump_log_returns=jumps,
    )
    payoffs = payoff_torch(payoff_name, paths, payoff_params)
    sync_device(device)
    elapsed = time.perf_counter() - start
    stderr = float((payoffs.std(unbiased=True) / math.sqrt(len(payoffs))).item())
    return PriceResult(float(payoffs.mean().item()), stderr, elapsed, n_paths, {"qmc_driver": "sobol"})


def price_american(
    model_cfg: P5Config,
    payoff_name: PayoffName,
    n_paths: int,
    n_steps: int,
    backend: BackendName,
    method: str = "lsmc",
    *,
    model_name: ModelName = "gbm",
    seed: int | None = None,
) -> PriceResult:
    if method != "lsmc":
        raise ValueError(f"Unsupported American pricing method '{method}'")
    if payoff_name not in AMERICAN_PAYOFFS:
        raise ValueError(f"American pricing requires an American payoff, received {payoff_name}")

    config = model_cfg
    model_params = build_model_params(config, model_name)
    model_params["n_steps"] = int(n_steps)
    payoff_fn = _american_payoff_fn(payoff_name)
    discount_factor = math.exp(-float(model_params["r"]) * float(model_params["T"]) / max(int(n_steps), 1))
    local_seed = config.simulation.seed if seed is None else seed
    metadata = {
        "basis": config.methods.lsmc.basis,
        "degree": int(config.methods.lsmc.degree),
        "exercise_dates": int(n_steps),
    }

    if backend == "cpu":
        start = time.perf_counter()
        paths = simulate_paths_cpu(
            model_name,
            model_params,
            n_paths=n_paths,
            seed=local_seed,
            antithetic=config.methods.standard_mc.use_antithetic,
        )
        cashflows = np.asarray(
            lsmc_cashflows(
                payoff_fn=lambda value: payoff_fn(value, K=float(config.simulation.K)),
                paths=paths,
                discount_factor=discount_factor,
                basis=config.methods.lsmc.basis,
                degree=int(config.methods.lsmc.degree),
            ),
            dtype=np.float64,
        )
        elapsed = time.perf_counter() - start
        stderr = 0.0 if cashflows.size < 2 else float(np.std(cashflows, ddof=1) / math.sqrt(cashflows.size))
        return PriceResult(float(np.mean(cashflows)), stderr, elapsed, n_paths, metadata)

    device = get_device(backend)
    sync_device(device)
    start = time.perf_counter()
    paths = simulate_paths_torch(
        model_name,
        model_params,
        n_paths=n_paths,
        device=device,
        seed=local_seed,
        antithetic=config.methods.standard_mc.use_antithetic,
    )
    cashflows = lsmc_cashflows(
        payoff_fn=lambda value: payoff_fn(value, K=float(config.simulation.K)),
        paths=paths,
        discount_factor=discount_factor,
        basis=config.methods.lsmc.basis,
        degree=int(config.methods.lsmc.degree),
    )
    if not isinstance(cashflows, torch.Tensor):
        cashflows = torch.as_tensor(cashflows, device=device, dtype=paths.dtype)
    sync_device(device)
    elapsed = time.perf_counter() - start
    if cashflows.numel() < 2:
        stderr = 0.0
    else:
        stderr = float((cashflows.std(unbiased=True) / math.sqrt(int(cashflows.numel()))).item())
    return PriceResult(float(cashflows.mean().item()), stderr, elapsed, n_paths, metadata)


def _mlmc_rates_fit(levels: np.ndarray, values: np.ndarray, base: int, decay: bool) -> tuple[float, float]:
    safe = np.clip(np.asarray(values, dtype=np.float64), 1e-14, None)
    slope, intercept = np.polyfit(levels.astype(np.float64), np.log(safe), 1)
    rate = (-slope if decay else slope) / math.log(base)
    constant = float(math.exp(intercept))
    return float(rate), constant


def _torch_coupled_inputs(
    model_name: ModelName,
    model_params: dict[str, float | int],
    level: int,
    M: int,
    n_paths: int,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    dtype = _torch_dtype(device)
    base_steps = int(model_params["n_steps"])
    n_steps_fine = base_steps * (M**level)
    n_steps_coarse = base_steps * (M ** max(level - 1, 0))
    if model_name == "gbm":
        fine = _torch_antithetic((n_paths, n_steps_fine), device, seed, antithetic=False)
        coarse = fine.reshape(n_paths, n_steps_coarse, M).sum(dim=2) / math.sqrt(M)
        return fine, coarse, None, None

    fine = _torch_antithetic((n_paths, n_steps_fine, 2), device, seed, antithetic=False)
    coarse = fine.reshape(n_paths, n_steps_coarse, M, 2).sum(dim=2) / math.sqrt(M)
    if model_name != "bates":
        return fine, coarse, None, None

    _torch_manual_seed(seed + 9_991)
    dt_fine = float(model_params["T"]) / n_steps_fine
    rate = float(model_params["lambda_j"]) * dt_fine
    counts = torch.poisson(torch.full((n_paths, n_steps_fine), rate, dtype=dtype)).to(device)
    jump_normals = torch.randn((n_paths, n_steps_fine), device=device, dtype=dtype)
    jump_fine = counts * float(model_params["mu_j"]) + counts.sqrt() * float(model_params["sigma_j"]) * jump_normals
    jump_coarse = jump_fine.reshape(n_paths, n_steps_coarse, M).sum(dim=2)
    return fine, coarse, jump_fine, jump_coarse


def _torch_mlmc_level(
    config: P5Config,
    model_name: ModelName,
    payoff_name: PayoffName,
    level: int,
    n_paths: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model_params = build_model_params(config, model_name)
    payoff_params = build_payoff_params(config, payoff_name)
    M = config.methods.mlmc.M

    if level == 0:
        paths = simulate_paths_torch(
            model_name,
            model_params,
            n_paths=n_paths,
            device=device,
            seed=seed,
            antithetic=False,
        )
        fine = payoff_torch(payoff_name, paths, payoff_params)
        coarse = torch.zeros_like(fine)
        return fine, coarse

    fine_normals, coarse_normals, jump_fine, jump_coarse = _torch_coupled_inputs(
        model_name,
        model_params,
        level=level,
        M=M,
        n_paths=n_paths,
        device=device,
        seed=seed,
    )
    fine_params = dict(model_params)
    coarse_params = dict(model_params)
    fine_params["n_steps"] = int(model_params["n_steps"]) * (M**level)
    coarse_params["n_steps"] = int(model_params["n_steps"]) * (M ** (level - 1))
    fine_paths = simulate_paths_torch(
        model_name,
        fine_params,
        n_paths=n_paths,
        device=device,
        seed=None,
        normals=fine_normals,
        jump_log_returns=jump_fine,
    )
    coarse_paths = simulate_paths_torch(
        model_name,
        coarse_params,
        n_paths=n_paths,
        device=device,
        seed=None,
        normals=coarse_normals,
        jump_log_returns=jump_coarse,
    )
    return payoff_torch(payoff_name, fine_paths, payoff_params), payoff_torch(payoff_name, coarse_paths, payoff_params)


def price_mlmc_cpu(config: P5Config, model_name: ModelName, payoff_name: PayoffName, n_paths: int, seed: int) -> PriceResult:
    model_params = build_model_params(config, model_name)
    model_params["seed"] = seed
    payoff_params = build_payoff_params(config, payoff_name)
    pricer = MLMCPricer(
        model_type=model_name,
        payoff_type=payoff_name,
        model_params=model_params,
        payoff_params=payoff_params,
        M=config.methods.mlmc.M,
        L_max=config.methods.mlmc.L_max,
    )
    epsilon = config.methods.mlmc.epsilon * math.sqrt(config.benchmark.n_paths_list[0] / max(n_paths, 1))
    start = time.perf_counter()
    rates = pricer.estimate_rates(n_pilot=max(config.methods.mlmc.pilot_paths, 128))
    price, stderr, _, details = pricer.price(epsilon=epsilon)
    elapsed = time.perf_counter() - start
    return PriceResult(
        price=price,
        stderr=stderr,
        elapsed=elapsed,
        effective_paths=int(sum(details["allocations"].values())),
        metadata={"epsilon": epsilon, "rates": rates, "allocations": details["allocations"]},
    )


def price_mlmc_torch(
    config: P5Config,
    model_name: ModelName,
    payoff_name: PayoffName,
    n_paths: int,
    seed: int,
    backend: BackendName,
) -> PriceResult:
    device = get_device(backend)
    M = config.methods.mlmc.M
    L_max = config.methods.mlmc.L_max
    epsilon = config.methods.mlmc.epsilon * math.sqrt(config.benchmark.n_paths_list[0] / max(n_paths, 1))
    pilot_paths = max(config.methods.mlmc.pilot_paths, 128)
    base_steps = config.simulation.n_steps

    pilot_records: list[dict[str, float]] = []
    sync_device(device)
    start = time.perf_counter()
    for level in range(L_max + 1):
        fine, coarse = _torch_mlmc_level(config, model_name, payoff_name, level, pilot_paths, seed + 7_919 * level, device)
        correction = fine - coarse
        pilot_records.append(
            {
                "level": float(level),
                "correction_mean": abs(float(correction.mean().item())),
                "correction_var": float(correction.var(unbiased=True).item()),
                "cost": float(base_steps * (M**level)),
            }
        )
    pilot_df = pd.DataFrame.from_records(pilot_records)
    fit_df = pilot_df.loc[pilot_df["level"] >= 1].copy()
    alpha, bias_constant = _mlmc_rates_fit(fit_df["level"].to_numpy(), fit_df["correction_mean"].to_numpy(), M, decay=True)
    beta, _ = _mlmc_rates_fit(fit_df["level"].to_numpy(), fit_df["correction_var"].to_numpy(), M, decay=True)
    gamma, _ = _mlmc_rates_fit(pilot_df["level"].to_numpy(), pilot_df["cost"].to_numpy(), M, decay=False)

    target_bias = epsilon / math.sqrt(2.0)
    chosen_level = 0
    while chosen_level < L_max and bias_constant * (M ** (-alpha * chosen_level)) > target_bias:
        chosen_level += 1

    levels = np.arange(chosen_level + 1)
    variances = np.array(
        [max(float(pilot_df.loc[pilot_df["level"] == level, "correction_var"].iloc[0]), 1e-12) for level in levels],
        dtype=np.float64,
    )
    costs = np.array([float(base_steps * (M**level)) for level in levels], dtype=np.float64)
    total = np.sum(np.sqrt(variances * costs))
    allocations = {
        int(level): max(
            32,
            math.ceil(2.0 * epsilon**-2 * total * math.sqrt(var / cost)),
        )
        for level, var, cost in zip(levels, variances, costs)
    }

    estimate = 0.0
    total_variance = 0.0
    for level, level_paths in allocations.items():
        fine, coarse = _torch_mlmc_level(config, model_name, payoff_name, level, level_paths, seed + 104_729 * level, device)
        correction = fine - coarse
        estimate += float(correction.mean().item())
        total_variance += float(correction.var(unbiased=True).item()) / level_paths
    sync_device(device)
    elapsed = time.perf_counter() - start
    return PriceResult(
        price=float(estimate),
        stderr=float(math.sqrt(max(total_variance, 0.0))),
        elapsed=elapsed,
        effective_paths=int(sum(allocations.values())),
        metadata={
            "epsilon": epsilon,
            "rates": {"alpha": alpha, "beta": beta, "gamma": gamma},
            "allocations": allocations,
        },
    )


def price_method(
    config: P5Config,
    method_name: MethodName | str,
    model_name: ModelName,
    payoff_name: PayoffName,
    backend: BackendName,
    n_paths: int,
    seed: int,
) -> PriceResult:
    if not _is_supported_pricing_combo(method_name, payoff_name):
        raise ValueError(f"Unsupported payoff/method combination: {payoff_name}/{method_name}")
    if backend == "cpu":
        if method_name == "standard_mc":
            return price_standard_mc_cpu(config, model_name, payoff_name, n_paths, seed)
        if method_name == "qmc":
            return price_qmc_cpu(config, model_name, payoff_name, n_paths, seed)
        if method_name == "mlmc":
            return price_mlmc_cpu(config, model_name, payoff_name, n_paths, seed)
        if method_name == "lsmc":
            return price_american(
                config,
                payoff_name,
                n_paths=n_paths,
                n_steps=config.methods.lsmc.exercise_dates,
                backend=backend,
                method="lsmc",
                model_name=model_name,
                seed=seed,
            )
    else:
        if method_name == "standard_mc":
            return price_standard_mc_torch(config, model_name, payoff_name, n_paths, seed, backend)
        if method_name == "qmc":
            return price_qmc_torch(config, model_name, payoff_name, n_paths, seed, backend)
        if method_name == "mlmc":
            return price_mlmc_torch(config, model_name, payoff_name, n_paths, seed, backend)
        if method_name == "lsmc":
            return price_american(
                config,
                payoff_name,
                n_paths=n_paths,
                n_steps=config.methods.lsmc.exercise_dates,
                backend=backend,
                method="lsmc",
                model_name=model_name,
                seed=seed,
            )
    raise ValueError(f"Unsupported method/backend combination: {method_name}/{backend}")


def price(
    config: P5Config,
    method_name: MethodName | str,
    model_name: ModelName,
    payoff_name: PayoffName,
    backend: BackendName,
    n_paths: int,
    seed: int,
) -> PriceResult:
    """Compatibility wrapper around price_method."""

    return price_method(config, method_name, model_name, payoff_name, backend, n_paths, seed)


def price_european_call(
    *,
    model: str,
    K: float,
    T: float,
    params: BatesParams | HHWParams | dict[str, Any],
    method: str = "standard_mc",
    n_paths: int = 100_000,
    n_steps: int = 200,
    backend: BackendName | str | torch.device = "auto",
    seed: int | None = 42,
    antithetic: bool = True,
    n_grid: int = 4096,
    alpha: float = 1.5,
) -> PriceResult:
    normalized_model = normalize_model_name(model)
    resolved_method = method.lower()
    if isinstance(backend, torch.device):
        device = backend
        backend_name = device.type
    else:
        backend_name = backend
        device = get_device(backend)

    start = time.perf_counter()
    if resolved_method in {"reference", "fft", "carr_madan"}:
        if normalized_model == "heston":
            heston_params = make_model_params("bates", params)
            assert isinstance(heston_params, BatesParams)
            price = heston_european_call_price(K=K, params=heston_params, T=T, n_grid=n_grid, alpha=alpha)
        elif normalized_model == "bates":
            bates_params = make_model_params("bates", params)
            assert isinstance(bates_params, BatesParams)
            price = bates_european_call_price(K=K, params=bates_params, T=T, n_grid=n_grid, alpha=alpha)
        elif normalized_model == "hhw":
            hhw_params = make_model_params("hhw", params)
            assert isinstance(hhw_params, HHWParams)
            price = hhw_european_call_price(K=K, params=hhw_params, T=T, n_grid=n_grid)
        else:
            raise ValueError(f"Unsupported European call model '{model}'")
        return PriceResult(price=price, stderr=0.0, elapsed=time.perf_counter() - start, effective_paths=0, metadata={"method": "reference"})

    if normalized_model == "bates":
        bates_params = make_model_params("bates", params)
        assert isinstance(bates_params, BatesParams)
        log_paths = gpu_simulate_bates(
            params=bates_params,
            T=T,
            n_steps=n_steps,
            n_paths=n_paths,
            device=device,
            seed=seed,
            antithetic=antithetic,
        )
        terminal = torch.exp(log_paths[:, -1])
        payoffs = math.exp(-bates_params.r * T) * torch.clamp(terminal - K, min=0.0)
    elif normalized_model == "hhw":
        hhw_params = make_model_params("hhw", params)
        assert isinstance(hhw_params, HHWParams)
        log_paths, r_paths = gpu_simulate_hhw(
            params=hhw_params,
            T=T,
            n_steps=n_steps,
            n_paths=n_paths,
            device=device,
            seed=seed,
            antithetic=antithetic,
        )
        terminal = torch.exp(log_paths[:, -1])
        dt = T / n_steps
        discounts = torch.exp(-dt * r_paths[:, :-1].sum(dim=1))
        payoffs = discounts * torch.clamp(terminal - K, min=0.0)
    else:
        raise ValueError(f"Unsupported European call model '{model}'")

    stderr = float((payoffs.std(unbiased=True) / math.sqrt(len(payoffs))).item())
    return PriceResult(
        price=float(payoffs.mean().item()),
        stderr=stderr,
        elapsed=time.perf_counter() - start,
        effective_paths=n_paths,
        metadata={"method": resolved_method, "backend": backend_name},
    )


def price_with_greeks(
    config: P5Config,
    model_name: ModelName,
    payoff_name: PayoffName,
    method: str = "aad",
    greeks: list[str] | None = None,
    *,
    backend: BackendName = "cpu",
    n_paths: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Return a standard MC price plus requested Greeks from the selected estimator."""

    if payoff_name in AMERICAN_PAYOFFS:
        raise ValueError("price_with_greeks currently supports European and path-dependent non-American payoffs only")

    normalized_method = method.lower()
    requested_greeks = _default_greeks_for_method(normalized_method) if greeks is None else [value.lower() for value in greeks]
    resolved_n_paths = int(config.benchmark.n_paths_list[0] if n_paths is None else n_paths)
    resolved_seed = int(config.simulation.seed if seed is None else seed)
    base_price = price(config, "standard_mc", model_name, payoff_name, backend, resolved_n_paths, resolved_seed)

    if model_name != "gbm":
        raise ValueError(f"price_with_greeks currently supports GBM only, received model '{model_name}'")

    if normalized_method == "aad":
        payoff_params = _aad_payoff_params(config, payoff_name)

        def raw_payoff(paths: torch.Tensor, params: dict[str, torch.Tensor]) -> torch.Tensor:
            local_params: dict[str, float | torch.Tensor] = {
                "K": params.get("K", torch.tensor(payoff_params["K"], dtype=paths.dtype, device=paths.device)),
                "r": params["r"],
                "T": params["T"],
            }
            if "H" in payoff_params:
                local_params["H"] = torch.tensor(payoff_params["H"], dtype=paths.dtype, device=paths.device)
            return payoff_torch_raw(payoff_name, paths, local_params)

        pricer = build_differentiable_gbm_pricer(
            raw_payoff,
            n_paths=resolved_n_paths,
            n_steps=config.simulation.n_steps,
            seed=resolved_seed,
        )
        aad_params = {
            "spot": float(config.simulation.S0),
            "sigma": float(config.models.gbm.sigma),
            "r": float(config.simulation.r),
            "T": float(config.simulation.T),
            "K": float(config.simulation.K),
        }
        greek_values = aad_price_and_greeks(pricer, aad_params, greeks=requested_greeks)
        greek_results = {
            greek: {"value": float(greek_values[greek]), "stderr": None}
            for greek in requested_greeks
        }
        return {
            "price": float(base_price.price),
            "stderr": float(base_price.stderr),
            "effective_paths": int(base_price.effective_paths),
            "method": normalized_method,
            "backend": backend,
            "greeks": greek_results,
            "metadata": base_price.metadata,
        }

    paths = _simulate_paths_for_greeks(config, model_name, resolved_n_paths, resolved_seed, backend)
    payoff_params = build_payoff_params(config, payoff_name)
    payoff_fn = lambda sample_paths: payoff_cpu(payoff_name, sample_paths, payoff_params)
    spot = float(config.simulation.S0)
    sigma = float(config.models.gbm.sigma)
    r = float(config.simulation.r)
    T = float(config.simulation.T)
    discount_factor = math.exp(-r * T)
    vol_sensitivities = None
    if normalized_method == "pathwise" and "vega" in requested_greeks:
        vol_sensitivities = _gbm_vol_sensitivities(paths, spot=spot, sigma=sigma, r=r, T=T)

    greek_results: dict[str, dict[str, float | None]] = {}
    for greek in requested_greeks:
        if normalized_method == "pathwise":
            if payoff_name not in PATHWISE_PAYOFF_KINDS:
                raise ValueError(f"Pathwise Greeks are not supported for payoff '{payoff_name}'")
            payoff_kind = PATHWISE_PAYOFF_KINDS[payoff_name]
            if greek == "delta":
                value, stderr = pathwise_delta(paths, payoff_fn, spot=spot, payoff_kind=payoff_kind)
            elif greek == "vega":
                assert vol_sensitivities is not None
                value, stderr = pathwise_vega(paths, vol_sensitivities, payoff_fn, payoff_kind=payoff_kind)
            else:
                raise ValueError(f"Pathwise supports only delta and vega, received '{greek}'")
        elif normalized_method == "lr":
            if greek == "delta":
                value, stderr = likelihood_ratio_delta(paths, payoff_fn, spot, sigma, r, T, discount_factor)
            elif greek == "gamma":
                value, stderr = likelihood_ratio_gamma(paths, payoff_fn, spot, sigma, r, T, discount_factor)
            else:
                raise ValueError(f"Likelihood-ratio supports only delta and gamma, received '{greek}'")
        elif normalized_method == "malliavin":
            if greek == "delta":
                value, stderr = malliavin_delta(paths, payoff_fn, spot, sigma, T, discount_factor)
            elif greek == "vega":
                value, stderr = malliavin_vega(paths, payoff_fn, sigma, T, discount_factor)
            else:
                raise ValueError(f"Malliavin supports only delta and vega, received '{greek}'")
        else:
            raise ValueError(f"Unsupported greek estimation method '{method}'")
        greek_results[greek] = {"value": float(value), "stderr": float(stderr)}

    return {
        "price": float(base_price.price),
        "stderr": float(base_price.stderr),
        "effective_paths": int(base_price.effective_paths),
        "method": normalized_method,
        "backend": backend,
        "greeks": greek_results,
        "metadata": base_price.metadata,
    }


def run_benchmark_matrix(
    config: P5Config,
    backends: list[BackendName],
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for model_name in config.models.enabled:
        for payoff_name in config.payoffs.enabled:
            for method_name in config.methods.enabled:
                if not _is_supported_pricing_combo(method_name, payoff_name):
                    continue
                for backend in backends:
                    for n_paths in config.benchmark.n_paths_list:
                        result = price_method(
                            config=config,
                            method_name=method_name,
                            model_name=model_name,
                            payoff_name=payoff_name,
                            backend=backend,
                            n_paths=n_paths,
                            seed=config.simulation.seed + n_paths,
                        )
                        records.append(
                            {
                                "model": model_name,
                                "payoff": payoff_name,
                                "method": method_name,
                                "backend": backend,
                                "n_paths": int(n_paths),
                                "effective_paths": int(result.effective_paths),
                                "price": float(result.price),
                                "stderr": float(result.stderr),
                                "time_sec": float(result.elapsed),
                                "paths_per_sec": float(result.effective_paths / max(result.elapsed, 1e-12)),
                                "metadata": result.metadata,
                            }
                        )
    return pd.DataFrame.from_records(records)
