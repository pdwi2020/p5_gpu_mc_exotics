from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from rich.console import Console
from rich.table import Table

from p5.config import P5Config, load_config
from p5.convergence import estimate_convergence_rates, plot_convergence, run_convergence_study
from p5.gpu_kernels import get_device
from p5.mc_mlmc import MLMCPricer
from p5.pricing import (
    CONVERGENCE_PAYOFFS,
    available_backends,
    build_model_params,
    build_payoff_params,
    require_cuda_backends,
    require_local_backends,
    run_benchmark_matrix,
)


console = Console()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _benchmark_to_csv(df: pd.DataFrame, path: Path) -> None:
    payload = df.copy()
    if "metadata" in payload.columns:
        payload["metadata"] = payload["metadata"].apply(lambda value: json.dumps(value, sort_keys=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    payload.to_csv(path, index=False)


def _benchmark_from_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "metadata" in df.columns:
        df["metadata"] = df["metadata"].apply(
            lambda value: json.loads(value) if isinstance(value, str) and value.strip() else {}
        )
    return df


def _make_pricer(config: P5Config, model_name: str, payoff_name: str) -> MLMCPricer:
    model_params = build_model_params(config, model_name) | {"seed": config.simulation.seed}
    payoff_params = build_payoff_params(config, payoff_name)
    return MLMCPricer(
        model_type=model_name,
        payoff_type=payoff_name,
        model_params=model_params,
        payoff_params=payoff_params,
        M=config.methods.mlmc.M,
        L_max=config.methods.mlmc.L_max,
    )


def run_convergence_artifacts(config: P5Config, run_root: Path) -> pd.DataFrame:
    plots_dir = run_root / "convergence_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for model_name in config.models.enabled:
        for payoff_name in [payoff for payoff in CONVERGENCE_PAYOFFS if payoff in config.payoffs.enabled]:
            pricer = _make_pricer(config, model_name, payoff_name)
            df = run_convergence_study(
                pricer,
                levels=config.convergence.levels,
                n_pilot=config.convergence.pilot_paths,
            )
            rates = estimate_convergence_rates(df)
            df = df.assign(model=model_name, payoff=payoff_name, alpha=rates["alpha"], beta=rates["beta"], gamma=rates["gamma"])
            plot_convergence(df[["level", "correction_mean", "correction_var", "cost"]], plots_dir / f"{model_name}_{payoff_name}.png")
            records.extend(df.to_dict(orient="records"))
    convergence_df = pd.DataFrame.from_records(records)
    convergence_df.to_csv(run_root / "convergence.csv", index=False)
    return convergence_df


def build_price_accuracy_table(benchmark_df: pd.DataFrame) -> pd.DataFrame:
    df = benchmark_df.copy()
    if df.empty:
        return pd.DataFrame(columns=["model", "payoff", "method", "backend", "n_paths", "reference_price", "abs_error", "rel_error"])

    reference_rows = (
        df.loc[(df["backend"] == "cpu") & (df["method"] == "standard_mc")]
        .sort_values(["model", "payoff", "n_paths"])
        .groupby(["model", "payoff"], as_index=False)
        .tail(1)[["model", "payoff", "price"]]
        .rename(columns={"price": "reference_price"})
    )
    merged = df.merge(reference_rows, on=["model", "payoff"], how="left")
    fallback = merged.groupby(["model", "payoff"])["price"].transform("mean")
    merged["reference_price"] = merged["reference_price"].fillna(fallback)
    merged["abs_error"] = (merged["price"] - merged["reference_price"]).abs()
    merged["rel_error"] = merged["abs_error"] / merged["reference_price"].abs().clip(lower=1e-12)
    columns = ["model", "payoff", "method", "backend", "n_paths", "reference_price", "abs_error", "rel_error"]
    return merged[columns].sort_values(["model", "payoff", "method", "backend", "n_paths"]).reset_index(drop=True)


def build_speedup_table(
    benchmark_df: pd.DataFrame,
    fast_backend: str,
    slow_backend: str,
    label: str,
    run_target: str,
) -> pd.DataFrame:
    base_cols = ["model", "payoff", "method", "n_paths"]
    scoped = benchmark_df.loc[benchmark_df["run_target"] == run_target]
    slow = scoped.loc[scoped["backend"] == slow_backend, base_cols + ["time_sec"]].rename(columns={"time_sec": "time_slow"})
    fast = scoped.loc[scoped["backend"] == fast_backend, base_cols + ["time_sec"]].rename(columns={"time_sec": "time_fast"})
    joined = slow.merge(fast, on=base_cols, how="inner")
    if joined.empty:
        return pd.DataFrame(columns=base_cols + ["speedup", "comparison"])
    joined["speedup"] = joined["time_slow"] / joined["time_fast"].clip(lower=1e-12)
    joined["comparison"] = label
    return joined


def write_speedup_plot(speedup_df: pd.DataFrame, output_path: Path, title: str) -> None:
    if speedup_df.empty:
        return
    plot_df = speedup_df.groupby(["comparison", "method"], as_index=False)["speedup"].mean()
    plt.figure(figsize=(7, 4))
    sns.barplot(data=plot_df, x="method", y="speedup", hue="comparison")
    plt.ylabel("Mean Speedup")
    plt.xlabel("Method")
    plt.title(title)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def write_speedup_summary(run_root: Path, benchmark_df: pd.DataFrame) -> dict[str, Any]:
    local_df = build_speedup_table(
        benchmark_df,
        fast_backend="mps",
        slow_backend="cpu",
        label="local_mps_vs_cpu",
        run_target="local",
    )
    cuda_df = build_speedup_table(
        benchmark_df,
        fast_backend="cuda",
        slow_backend="cpu",
        label="remote_cuda_vs_cpu",
        run_target="cuda",
    )
    payload = {
        "local_mps_vs_cpu": {
            "rows": int(len(local_df)),
            "mean_speedup": float(local_df["speedup"].mean()) if not local_df.empty else None,
            "median_speedup": float(local_df["speedup"].median()) if not local_df.empty else None,
        },
        "remote_cuda_vs_cpu": {
            "rows": int(len(cuda_df)),
            "mean_speedup": float(cuda_df["speedup"].mean()) if not cuda_df.empty else None,
            "median_speedup": float(cuda_df["speedup"].median()) if not cuda_df.empty else None,
        },
    }
    _write_json(run_root / "speedup_summary.json", payload)
    write_speedup_plot(local_df, run_root / "local_speedup.png", "Local MPS vs CPU Speedup")
    write_speedup_plot(cuda_df, run_root / "cuda_speedup.png", "Remote CUDA vs CPU Speedup")
    return payload


def _summary_payload(config: P5Config, benchmark_df: pd.DataFrame, convergence_df: pd.DataFrame, speedups: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_name": config.run_name,
        "benchmark_rows": int(len(benchmark_df)),
        "convergence_rows": int(len(convergence_df)),
        "models": list(config.models.enabled),
        "payoffs": list(config.payoffs.enabled),
        "methods": list(config.methods.enabled),
        "local_backends_available": [backend for backend in available_backends(config.benchmark.local_backends)],
        "cuda_backends_available": [backend for backend in available_backends(config.benchmark.cuda_backends)],
        "mps_available": get_device("mps").type == "mps",
        "cuda_available": get_device("cuda").type == "cuda",
        "speedup_summary": speedups,
    }


def write_alpha_trace(config: P5Config, run_root: Path, summary: dict[str, Any]) -> None:
    trace_dir = config.alpha_trace_root()
    trace_dir.mkdir(parents=True, exist_ok=True)
    blueprint = {
        "project": "p5_gpu_mc_exotics",
        "run_name": config.run_name,
        "models": list(config.models.enabled),
        "payoffs": list(config.payoffs.enabled),
        "methods": list(config.methods.enabled),
        "artifacts": {
            "summary": str(run_root / "summary.json"),
            "benchmark_merged": str(run_root / "benchmark_merged.csv"),
            "convergence": str(run_root / "convergence.csv"),
            "price_accuracy": str(run_root / "price_accuracy_table.csv"),
        },
        "verification": summary,
    }
    ambiguity = "\n".join(
        [
            "# P5 Ambiguity Log",
            "",
            "- Heston uses full-truncation Euler on both CPU and torch backends.",
            "- Bates jump increments are modeled as compound-Poisson log jumps; QMC maps Sobol uniforms into Poisson counts plus Gaussian jump sizes.",
            "- Multi-factor Sobol construction applies Brownian bridge independently to each Brownian factor, then combines factors inside the Heston/Bates simulator.",
            "- GPU support is required for standard MC, QMC, and MLMC in v1 so the benchmark matrix stays comparable across methods instead of treating GPU as a one-off accelerator.",
            "- Dual-target benchmarking is split into local MPS and remote CUDA workflows because the current machine exposes MPS but not CUDA, while the artifact schema is shared for mechanical merging.",
            "- MLMC uses epsilon scaling from the configured path budgets so the public benchmark matrix can compare all three methods under one budget surface.",
        ]
    )
    _write_json(trace_dir / "blueprint.json", blueprint)
    (trace_dir / "ambiguity_log.md").write_text(ambiguity, encoding="utf-8")


def write_summary_table(benchmark_df: pd.DataFrame, title: str) -> None:
    table = Table(title=title)
    for column in ["model", "payoff", "method", "backend", "n_paths", "price", "stderr", "time_sec"]:
        table.add_column(column)
    preview = benchmark_df.sort_values(["model", "payoff", "method", "backend", "n_paths"]).head(12)
    for row in preview.itertuples(index=False):
        table.add_row(
            str(row.model),
            str(row.payoff),
            str(row.method),
            str(row.backend),
            str(row.n_paths),
            f"{row.price:.6f}",
            f"{row.stderr:.6f}",
            f"{row.time_sec:.4f}",
        )
    console.print(table)


def _persist_run(run_root: Path, benchmark_df: pd.DataFrame, convergence_df: pd.DataFrame, config: P5Config) -> dict[str, Any]:
    tagged = benchmark_df.copy()
    if "run_target" not in tagged.columns:
        tagged["run_target"] = "local"
    tagged.to_csv(run_root / "benchmark_merged.csv", index=False)
    accuracy_df = build_price_accuracy_table(tagged)
    accuracy_df.to_csv(run_root / "price_accuracy_table.csv", index=False)
    speedups = write_speedup_summary(run_root, tagged)
    summary = _summary_payload(config, tagged, convergence_df, speedups)
    _write_json(run_root / "summary.json", summary)
    write_alpha_trace(config, run_root, summary)
    return summary


def run_local_pipeline(config: P5Config) -> Path:
    run_root = config.results_root()
    local_dir = run_root / "local"
    local_dir.mkdir(parents=True, exist_ok=True)
    benchmark_df = run_benchmark_matrix(config, require_local_backends(config))
    benchmark_df["run_target"] = "local"
    _benchmark_to_csv(benchmark_df, local_dir / "benchmark.csv")
    convergence_df = run_convergence_artifacts(config, run_root)
    _persist_run(run_root, benchmark_df, convergence_df, config)
    write_summary_table(benchmark_df, title=f"P5 {config.run_name} Local Preview")
    console.print(f"Saved local artifacts to {run_root}")
    return run_root


def run_cuda_pipeline(config: P5Config) -> Path:
    run_root = config.results_root()
    cuda_dir = run_root / "cuda"
    cuda_dir.mkdir(parents=True, exist_ok=True)
    benchmark_df = run_benchmark_matrix(config, require_cuda_backends(config))
    benchmark_df["run_target"] = "cuda"
    _benchmark_to_csv(benchmark_df, cuda_dir / "benchmark.csv")
    _write_json(
        cuda_dir / "summary.json",
        {
            "run_name": config.run_name,
            "rows": int(len(benchmark_df)),
            "backends": sorted(set(benchmark_df["backend"].tolist())),
        },
    )
    write_summary_table(benchmark_df, title=f"P5 {config.run_name} CUDA Preview")
    console.print(f"Saved CUDA artifacts to {cuda_dir}")
    return cuda_dir


def merge_cuda_results(config: P5Config, cuda_dir: str | Path | None = None) -> Path:
    run_root = config.results_root()
    local_path = run_root / "local" / "benchmark.csv"
    if not local_path.exists():
        raise FileNotFoundError(f"Local benchmark missing at {local_path}; run `make run` first")

    local_df = _benchmark_from_csv(local_path)
    resolved_cuda_dir = Path(cuda_dir) if cuda_dir is not None else run_root / "cuda"
    cuda_path = resolved_cuda_dir / "benchmark.csv"
    if not cuda_path.exists():
        raise FileNotFoundError(f"CUDA benchmark missing at {cuda_path}; run `make cuda-benchmark` or provide --cuda-dir")

    cuda_df = _benchmark_from_csv(cuda_path)
    benchmark_df = pd.concat([local_df, cuda_df], ignore_index=True)
    convergence_path = run_root / "convergence.csv"
    convergence_df = pd.read_csv(convergence_path) if convergence_path.exists() else pd.DataFrame()
    _persist_run(run_root, benchmark_df, convergence_df, config)
    console.print(f"Merged CUDA artifacts into {run_root}")
    return run_root


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P5 benchmark and reporting pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command in ("smoke", "run", "cuda-benchmark"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--config", required=True)

    merge = subparsers.add_parser("merge-cuda")
    merge.add_argument("--config", required=True)
    merge.add_argument("--cuda-dir", required=False)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = load_config(args.config)
    if args.command in {"smoke", "run"}:
        run_local_pipeline(config)
        return
    if args.command == "cuda-benchmark":
        run_cuda_pipeline(config)
        return
    if args.command == "merge-cuda":
        merge_cuda_results(config, cuda_dir=args.cuda_dir)
        return
    raise ValueError(f"Unknown command {args.command}")


if __name__ == "__main__":
    main()
