from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Sequence

import matplotlib
import numpy as np
import pandas as pd

from p5.mc_qmc import sobol_normal
from p5.models import simulate_gbm, simulate_heston
from p5.payoffs import asian_arithmetic_call, barrier_up_out_call, european_call, lookback_fixed_call


matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_N_PATHS = [1024, 4096, 16384, 65536, 262144]
DEFAULT_MODELS = ["gbm", "heston"]
DEFAULT_PAYOFFS = ["european_call", "asian_call", "lookback_call", "barrier_up_and_out_call"]
GBM = {"S0": 100.0, "r": 0.05, "sigma": 0.2, "T": 1.0}
HESTON = {"S0": 100.0, "v0": 0.04, "r": 0.05, "kappa": 2.0, "theta": 0.04, "xi": 0.3, "rho": -0.7, "T": 1.0}
K = 100.0
B = 120.0


def _payoff(name: str, paths: np.ndarray) -> np.ndarray:
    if name == "european_call":
        return european_call(paths, K=K, r=0.05, T=1.0)
    if name == "asian_call":
        return asian_arithmetic_call(paths, K=K, r=0.05, T=1.0)
    if name == "lookback_call":
        return lookback_fixed_call(paths, K=K, r=0.05, T=1.0)
    if name == "barrier_up_and_out_call":
        return barrier_up_out_call(paths, K=K, H=B, r=0.05, T=1.0)
    raise ValueError(f"Unsupported payoff '{name}'")


def _normals(method: str, n_paths: int, n_steps: int, n_factors: int, seed: int) -> np.ndarray:
    shape = (n_paths, n_steps) if n_factors == 1 else (n_paths, n_steps, n_factors)
    if method == "sobol":
        return sobol_normal(n_paths, n_steps * n_factors, seed=seed).reshape(shape)
    return np.random.default_rng(seed).standard_normal(shape)


def _simulate(model: str, method: str, n_paths: int, n_steps: int, seed: int) -> np.ndarray:
    if model == "gbm":
        return simulate_gbm(n_steps=n_steps, n_paths=n_paths, normals=_normals(method, n_paths, n_steps, 1, seed), **GBM)
    if model == "heston":
        paths, _ = simulate_heston(
            n_steps=n_steps,
            n_paths=n_paths,
            normals=_normals(method, n_paths, n_steps, 2, seed),
            **HESTON,
        )
        return paths
    raise ValueError(f"Unsupported model '{model}'")


def _repeat_price(model: str, payoff: str, method: str, n_paths: int, n_steps: int, seed: int) -> tuple[float, float]:
    start = time.perf_counter()
    price = float(_payoff(payoff, _simulate(model, method, n_paths, n_steps, seed)).mean())
    return price, time.perf_counter() - start


def _summary_entry(frame: pd.DataFrame, model: str, payoff: str, n_max: int) -> dict[str, float]:
    subset = frame[(frame["model"] == model) & (frame["payoff"] == payoff)]
    result: dict[str, float] = {}
    for method in ("pseudo", "sobol"):
        sample = subset[(subset["method"] == method) & (subset["rmse"] > 0.0)]
        logs = np.polyfit(np.log(sample["n_paths"]), np.log(sample["rmse"]), deg=1) if len(sample) >= 2 else [math.nan, 0.0]
        result[f"{method}_slope"] = float(logs[0])
    high = subset[subset["n_paths"] == n_max].set_index("method")
    denom = float(high.loc["sobol", "rmse"])
    result["speedup_at_n_max"] = float(high.loc["pseudo", "rmse"] / denom) if denom > 0.0 else math.inf
    return result


def _plot(frame: pd.DataFrame, output: Path) -> None:
    combos = list(frame[["model", "payoff"]].drop_duplicates().itertuples(index=False, name=None))
    fig, axes = plt.subplots(len(combos), 1, figsize=(7.5, 3.0 * len(combos)), squeeze=False)
    for axis, (model, payoff) in zip(axes.ravel(), combos):
        subset = frame[(frame["model"] == model) & (frame["payoff"] == payoff)]
        for method, color in (("pseudo", "#1f77b4"), ("sobol", "#d62728")):
            series = subset[subset["method"] == method]
            axis.plot(series["n_paths"], series["rmse"], marker="o", color=color, label=method)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(f"{model} / {payoff}")
        axis.set_xlabel("n_paths")
        axis.set_ylabel("RMSE")
        axis.grid(alpha=0.3)
        axis.legend()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run_study(
    out_dir: str | Path,
    *,
    models: Sequence[str] = DEFAULT_MODELS,
    payoffs: Sequence[str] = DEFAULT_PAYOFFS,
    n_paths_list: Sequence[int] = (1024, 4096, 16384),
    n_steps: int = 100,
    repeats: int = 8,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    raw: list[dict[str, float | int | str]] = []
    for model in models:
        for payoff in payoffs:
            for n_paths in n_paths_list:
                for method in ("pseudo", "sobol"):
                    for rep in range(repeats):
                        price, runtime_s = _repeat_price(model, payoff, method, int(n_paths), n_steps, seed + rep)
                        raw.append(
                            {
                                "model": model,
                                "payoff": payoff,
                                "n_paths": int(n_paths),
                                "method": method,
                                "repeat": rep,
                                "price": price,
                                "runtime_s": runtime_s,
                            }
                        )
    runs = pd.DataFrame(raw)
    records: list[dict[str, float | int | str]] = []
    for (model, payoff), combo in runs.groupby(["model", "payoff"]):
        reference = combo[(combo["method"] == "pseudo") & (combo["n_paths"] == max(n_paths_list))]["price"].mean()
        for (n_paths, method), sample in combo.groupby(["n_paths", "method"]):
            prices = sample["price"].to_numpy(dtype=np.float64)
            records.append(
                {
                    "model": model,
                    "payoff": payoff,
                    "n_paths": int(n_paths),
                    "method": method,
                    "mean_price": float(prices.mean()),
                    "rmse": float(np.sqrt(np.mean((prices - reference) ** 2))),
                    "std_error": float(prices.std(ddof=1) / math.sqrt(len(prices))) if len(prices) > 1 else 0.0,
                    "runtime_s": float(sample["runtime_s"].mean()),
                }
            )
    frame = pd.DataFrame(records).sort_values(["model", "payoff", "n_paths", "method"]).reset_index(drop=True)
    summary = {
        f"{model}::{payoff}": _summary_entry(frame, model, payoff, max(n_paths_list))
        for model in models
        for payoff in payoffs
    }
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path / "qmc_convergence.csv", index=False)
    _plot(frame, out_path / "qmc_convergence.png")
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return frame, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sobol QMC convergence study")
    parser.add_argument("--out-dir", default="results/qmc_convergence")
    parser.add_argument("--n-max", type=int, default=16384)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", default="gbm,heston")
    parser.add_argument("--payoffs", default="european_call,asian_call,lookback_call,barrier_up_and_out_call")
    parser.add_argument("--n-paths", default="")
    args = parser.parse_args(list(argv) if argv is not None else None)
    models = [part for part in args.models.split(",") if part]
    payoffs = [part for part in args.payoffs.split(",") if part]
    n_paths_list = [int(part) for part in args.n_paths.split(",") if part] or [n for n in DEFAULT_N_PATHS if n <= args.n_max]
    frame, summary = run_study(args.out_dir, models=models, payoffs=payoffs, n_paths_list=n_paths_list, repeats=args.repeats, seed=args.seed)
    pseudo = np.nanmean([entry["pseudo_slope"] for entry in summary.values()])
    sobol = np.nanmean([entry["sobol_slope"] for entry in summary.values()])
    n_label = 65536 if 65536 in n_paths_list else max(n_paths_list)
    reductions = []
    for model in models:
        for payoff in payoffs:
            subset = frame[(frame["model"] == model) & (frame["payoff"] == payoff) & (frame["n_paths"] == n_label)].set_index("method")
            reductions.append(float(subset.loc["pseudo", "rmse"] / subset.loc["sobol", "rmse"]))
    print("QMC CONVERGENCE STUDY")
    print(f"models: {', '.join(models)}")
    print(f"payoffs: {', '.join(payoffs)}")
    print(f"pseudo slope (avg): {pseudo:.2f} (theoretical -0.5)")
    print(f"sobol  slope (avg): {sobol:.2f} (theoretical close to -1.0 with smoothness)")
    print(f"median variance reduction at n={n_label}: {float(np.median(reductions)):.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
