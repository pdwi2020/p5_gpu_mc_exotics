from __future__ import annotations

"""Extend the existing GBM/Heston grid to GBM/Heston/Bates/HHW plus Sobol rows."""

import math
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import norm, poisson

from p5.bates import BatesParams, bates_european_call_price, heston_european_call_price
from p5.gpu_kernels import get_device, gpu_simulate_bates, gpu_simulate_hhw
from p5.hhw import HHWParams, flat_theta_r_curve, hhw_european_call_price
from p5.mc_qmc import sobol_normal
from p5.pricing import available_backends, payoff_torch_raw, run_benchmark_matrix, simulate_paths_torch, sync_device


DEFAULT_PAYOFFS = ["european_call", "european_put", "asian_arithmetic_call", "barrier_up_out_call"]
METHOD_MAP = {"standard": "standard_mc", "sobol": "qmc"}


def _torch_dtype_for(device: torch.device) -> torch.dtype: return torch.float32 if device.type == "mps" else torch.float64


def build_extended_grid_config(
    *,
    models: list[str] | None = None,
    payoffs: list[str] | None = None,
    n_paths_grid: list[int] | None = None,
    backends: list[str] | None = None,
    repeats: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    from p5.config import load_config

    base = load_config()
    return {
        "models": models or ["gbm", "heston", "bates", "hhw"],
        "payoffs": payoffs or DEFAULT_PAYOFFS,
        "methods": ["standard", "sobol"],
        "n_paths_grid": n_paths_grid or [1024, 4096, 16384],
        "backends": backends or ["cpu", "mps", "cuda"],
        "repeats": repeats,
        "seed": seed,
        "simulation": base.simulation.model_dump(),
        "barrier_H": float(base.payoffs.barrier_H),
        "model_params": {
            "gbm": base.models.gbm.model_dump(),
            "heston": base.models.heston.model_dump(),
            "bates": base.models.bates.model_dump(),
            "hhw": {"q": 0.01, "kappa": 1.8, "theta_v": 0.04, "sigma_v": 0.25, "rho_sv": -0.55, "v0": 0.04, "a": 0.7, "sigma_r": 0.015, "rho_sr": 0.25, "rho_vr": -0.15, "rate": float(base.simulation.r)},
        },
    }


def _bates(cfg: dict[str, Any], model: str) -> BatesParams:
    sim, raw = cfg["simulation"], cfg["model_params"][model]
    return BatesParams(sim["S0"], sim["r"], 0.0, raw["kappa"], raw["theta"], raw["xi"], raw["rho"], raw["v0"], raw.get("lambda_j", 0.0), raw.get("mu_j", 0.0), raw.get("sigma_j", 0.0))


def _hhw(cfg: dict[str, Any]) -> HHWParams:
    sim, raw = cfg["simulation"], cfg["model_params"]["hhw"]
    return HHWParams(sim["S0"], raw["q"], raw["kappa"], raw["theta_v"], raw["sigma_v"], raw["rho_sv"], raw["v0"], raw["a"], raw["sigma_r"], raw["rho_sr"], raw["rho_vr"], flat_theta_r_curve(raw["rate"], raw["a"]))


def _bs(call: bool, s0: float, k: float, r: float, t: float, sigma: float) -> float:
    if sigma <= 0.0 or t <= 0.0:
        intrinsic = max(s0 - k * math.exp(-r * t), 0.0)
        return intrinsic if call else intrinsic - s0 + k * math.exp(-r * t)
    vol = sigma * math.sqrt(t)
    d1 = (math.log(s0 / k) + (r + 0.5 * sigma * sigma) * t) / vol
    d2 = d1 - vol
    cdf = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    call_px = s0 * cdf(d1) - k * math.exp(-r * t) * cdf(d2)
    return call_px if call else call_px - s0 + k * math.exp(-r * t)


def _ref(cfg: dict[str, Any], model: str, payoff: str) -> float:
    sim = cfg["simulation"]
    if payoff == "european_call":
        if model == "gbm":
            return _bs(True, sim["S0"], sim["K"], sim["r"], sim["T"], cfg["model_params"]["gbm"]["sigma"])
        if model == "heston":
            return heston_european_call_price(sim["K"], _bates(cfg, "heston"), sim["T"])
        if model == "bates":
            return bates_european_call_price(sim["K"], _bates(cfg, "bates"), sim["T"])
        return hhw_european_call_price(sim["K"], _hhw(cfg), sim["T"])
    if payoff == "european_put":
        call = _ref(cfg, model, "european_call")
        spot = sim["S0"] if model != "hhw" else sim["S0"] * math.exp(-cfg["model_params"]["hhw"]["q"] * sim["T"])
        disc = math.exp(-sim["r"] * sim["T"]) if model != "hhw" else _hhw(cfg).zero_coupon_bond(sim["T"])
        return call - spot + sim["K"] * disc
    return math.nan


def _sobol_bates_inputs(n_paths: int, steps: int, t: float, seed: int, params: BatesParams) -> tuple[np.ndarray, np.ndarray]:
    draws = sobol_normal(n_paths, steps * 4, seed=seed)
    normals = draws[:, : 2 * steps].reshape(n_paths, steps, 2)
    counts_u = np.clip(norm.cdf(draws[:, 2 * steps : 3 * steps]), 1e-12, 1.0 - 1e-12)
    counts = poisson.ppf(counts_u, mu=params.lambda_j * t / steps).astype(np.float64)
    jumps = counts * params.mu_j + np.sqrt(counts) * params.sigma_j * draws[:, 3 * steps :].reshape(n_paths, steps)
    return normals, jumps


def _hhw_sobol(params: HHWParams, t: float, steps: int, n_paths: int, device: torch.device, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = _torch_dtype_for(device)
    dt, sqrt_dt = t / steps, math.sqrt(t / steps)
    z = torch.as_tensor(sobol_normal(n_paths, steps * 3, seed=seed), device=device, dtype=dtype).reshape(n_paths, steps, 3)
    corr = torch.as_tensor(params.correlation_matrix(), device=device, dtype=dtype)
    shocks = z @ torch.linalg.cholesky(corr).T
    log_paths = torch.empty((n_paths, steps + 1), device=device, dtype=dtype)
    r_paths = torch.empty_like(log_paths)
    var = torch.full((n_paths,), max(params.v0, 0.0), device=device, dtype=dtype)
    rate = torch.full((n_paths,), params.initial_rate(), device=device, dtype=dtype)
    log_paths[:, 0], r_paths[:, 0] = math.log(params.s0), params.initial_rate()
    for i in range(steps):
        v_pos = torch.clamp(var, min=0.0)
        log_paths[:, i + 1] = log_paths[:, i] + (rate - params.q - 0.5 * v_pos) * dt + torch.sqrt(v_pos) * sqrt_dt * shocks[:, i, 0]
        var = torch.clamp(var + params.kappa * (params.theta_v - v_pos) * dt + params.sigma_v * torch.sqrt(v_pos) * sqrt_dt * shocks[:, i, 1], min=0.0)
        rate = rate + (float(params.theta_r_curve(i * dt)) - params.a * rate) * dt + params.sigma_r * sqrt_dt * shocks[:, i, 2]
        r_paths[:, i + 1] = rate
    return log_paths, r_paths


def _custom_row(cfg: dict[str, Any], model: str, payoff: str, method: str, backend: str, n_paths: int, repeat_idx: int) -> dict[str, Any]:
    sim, device = cfg["simulation"], get_device(backend)
    dtype = _torch_dtype_for(device)
    seed = int(cfg["seed"]) + repeat_idx * 10_000 + n_paths
    params = {"K": sim["K"], "H": cfg["barrier_H"], "r": 0.0, "T": 0.0}
    sync_device(device); start = time.perf_counter()
    if model == "bates":
        model_params = _bates(cfg, "bates")
        if method == "sobol":
            normals, jumps = _sobol_bates_inputs(n_paths, sim["n_steps"], sim["T"], seed, model_params)
            paths = simulate_paths_torch("bates", {"S0": sim["S0"], "r": sim["r"], "T": sim["T"], "n_steps": sim["n_steps"], "v0": model_params.v0, "kappa": model_params.kappa, "theta": model_params.theta, "xi": model_params.sigma_v, "rho": model_params.rho, "lambda_j": model_params.lambda_j, "mu_j": model_params.mu_j, "sigma_j": model_params.sigma_j}, n_paths, device, None, False, torch.as_tensor(normals, device=device, dtype=dtype), torch.as_tensor(jumps, device=device, dtype=dtype))
            payoffs = math.exp(-model_params.r * sim["T"]) * payoff_torch_raw(payoff, paths, params)
        else:
            log_paths = gpu_simulate_bates(model_params, sim["T"], sim["n_steps"], n_paths, device, seed=seed, antithetic=True)
            payoffs = math.exp(-model_params.r * sim["T"]) * payoff_torch_raw(payoff, torch.exp(log_paths), params)
    else:
        model_params = _hhw(cfg)
        log_paths, r_paths = _hhw_sobol(model_params, sim["T"], sim["n_steps"], n_paths, device, seed) if method == "sobol" else gpu_simulate_hhw(model_params, sim["T"], sim["n_steps"], n_paths, device, seed=seed, antithetic=True)
        payoffs = torch.exp(-(sim["T"] / sim["n_steps"]) * r_paths[:, :-1].sum(dim=1)) * payoff_torch_raw(payoff, torch.exp(log_paths), params)
    sync_device(device); runtime = time.perf_counter() - start
    mean = float(payoffs.mean().item())
    se = float((payoffs.std(unbiased=True) / math.sqrt(n_paths)).item())
    ref = _ref(cfg, model, payoff)
    return {"model": model, "payoff": payoff, "n_paths": n_paths, "method": method, "backend": backend, "mean_price": mean, "std_error": se, "ref_price": ref, "abs_error": abs(mean - ref) if math.isfinite(ref) else math.nan, "runtime_s": runtime, "repeat_idx": repeat_idx}


def run_extended_grid(config: dict[str, Any], out_dir: Path | str) -> pd.DataFrame:
    from p5.config import load_config

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    backends = available_backends(list(config["backends"]))
    if not backends:
        raise ValueError("No requested backends are available")
    refs = {(m, p): _ref(config, m, p) for m in config["models"] for p in config["payoffs"]}
    rows: list[dict[str, Any]] = []
    for repeat_idx in range(int(config["repeats"])):
        for method in config["methods"]:
            delegate = [m for m in config["models"] if m in {"gbm", "heston"}]
            if delegate and method in METHOD_MAP:
                cfg = load_config().model_copy(deep=True)
                cfg.models.enabled, cfg.payoffs.enabled = delegate, list(config["payoffs"])
                cfg.methods.enabled, cfg.benchmark.n_paths_list, cfg.simulation.seed = [METHOD_MAP[method]], list(config["n_paths_grid"]), int(config["seed"]) + repeat_idx * 10_000
                for row in run_benchmark_matrix(cfg, backends).itertuples(index=False):
                    ref = refs[(row.model, row.payoff)]
                    rows.append({"model": row.model, "payoff": row.payoff, "n_paths": int(row.n_paths), "method": method, "backend": row.backend, "mean_price": float(row.price), "std_error": float(row.stderr), "ref_price": ref, "abs_error": abs(float(row.price) - ref) if math.isfinite(ref) else math.nan, "runtime_s": float(row.time_sec), "repeat_idx": repeat_idx})
        for model in [m for m in config["models"] if m in {"bates", "hhw"}]:
            for payoff in config["payoffs"]:
                for method in config["methods"]:
                    for backend in backends:
                        for n_paths in config["n_paths_grid"]:
                            rows.append(_custom_row(config, model, payoff, method, backend, int(n_paths), repeat_idx))
    df = pd.DataFrame(rows, columns=["model", "payoff", "n_paths", "method", "backend", "mean_price", "std_error", "ref_price", "abs_error", "runtime_s", "repeat_idx"])
    df.to_csv(out / "extended_benchmark_grid.csv", index=False)
    plot_df = df.loc[df["abs_error"].notna()].groupby(["model", "payoff", "method", "backend", "n_paths"], as_index=False).agg(rmse=("abs_error", lambda s: float(np.sqrt(np.mean(np.square(s))))))
    groups = list(df[["model", "payoff"]].drop_duplicates().itertuples(index=False, name=None))
    fig, axes = plt.subplots(len(groups), 1, figsize=(8, max(3, 2.2 * len(groups))), squeeze=False)
    for ax, (model, payoff) in zip(axes.ravel(), groups, strict=False):
        scoped = plot_df.loc[(plot_df["model"] == model) & (plot_df["payoff"] == payoff)]
        for key, grp in scoped.groupby(["method", "backend"]):
            ax.plot(grp["n_paths"], grp["rmse"], marker="o", label="/".join(key))
        ax.set(xscale="log", yscale="log", title=f"{model} / {payoff}", xlabel="n_paths", ylabel="RMSE")
        if not scoped.empty:
            ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "extended_benchmark_convergence.png", dpi=160, bbox_inches="tight"); plt.close(fig)
    return df


def summarize_extended_grid(df: pd.DataFrame) -> dict[str, Any]:
    grouped = df.groupby(["model", "method", "backend"], as_index=False).agg(median_runtime_s=("runtime_s", "median"), median_abs_error=("abs_error", "median"), total_paths=("n_paths", "sum"), total_runtime_s=("runtime_s", "sum"))
    grouped["samples_per_second"] = grouped["total_paths"] / grouped["total_runtime_s"].clip(lower=1e-12)
    return {"rows": int(len(df)), "aggregates": grouped.drop(columns=["total_paths", "total_runtime_s"]).to_dict(orient="records")}
