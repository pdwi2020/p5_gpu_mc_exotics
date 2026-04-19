from __future__ import annotations

# COLAB SETUP
# Step 1 (Colab cell): clone repo + install deps
# !git clone <repo-url> p5_gpu_mc_exotics && cd p5_gpu_mc_exotics && pip install -e .
# Step 2 (Colab cell): execute
# !cd p5_gpu_mc_exotics && python scripts/run_l4_benchmark.py --mode colab --out-dir results/l4_run
# Step 3 (Colab cell): download the artifact dir
# !zip -r l4_results.zip p5_gpu_mc_exotics/results/l4_run && from google.colab import files; files.download('l4_results.zip')

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from p5.extended_benchmark_grid import build_extended_grid_config, run_extended_grid, summarize_extended_grid


def detect_backend() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_mode(mode: str) -> str:
    return "colab" if mode == "auto" and torch.cuda.is_available() else ("local" if mode == "auto" else mode)


def build_runtime_config(mode: str) -> dict[str, Any]:
    if mode == "colab":
        return build_extended_grid_config(backends=["cpu", "cuda"], n_paths_grid=[8192, 32768, 131072, 524288])
    # MPS dropped from local default because the bates/hhw kernels require float64; users with float32-tolerance can pass --backends mps explicitly via env or CLI extension if added later.
    backends = ["cpu"]
    return build_extended_grid_config(backends=backends, n_paths_grid=[1024, 4096, 16384])


def _row_label(row: Any) -> str:
    return f"{row.model}/{row.payoff}/{row.n_paths}/{row.method}/{row.backend}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--mode", choices=["auto", "local", "colab"], default="auto")
    args = parser.parse_args(argv)

    resolved_mode = resolve_mode(args.mode)
    out_dir = Path(args.out_dir or ("results/l4_run" if resolved_mode == "colab" else "results/l4_smoke"))
    config = build_runtime_config(resolved_mode)
    df = run_extended_grid(config, out_dir)
    summary = summarize_extended_grid(df)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    fastest = df.nsmallest(1, "runtime_s").iloc[0]
    slowest = df.nlargest(1, "runtime_s").iloc[0]
    print(
        "\n".join(
            [
                "L4 BENCHMARK",
                f"mode: {args.mode}",
                f"backend: {detect_backend()}",
                f"n_models: {len(config['models'])}",
                f"n_payoffs: {len(config['payoffs'])}",
                f"n_paths_grid: {config['n_paths_grid']}",
                f"median runtime per cell: {df['runtime_s'].median():.1f} s",
                f"fastest cell: {_row_label(fastest)} at {fastest.runtime_s:.1f} s",
                f"slowest cell: {_row_label(slowest)} at {slowest.runtime_s:.1f} s",
                f"output: {out_dir / 'extended_benchmark_grid.csv'}",
            ]
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
