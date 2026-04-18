from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from p5.mc_mlmc import MLMCPricer


def run_convergence_study(pricer: MLMCPricer, levels: list[int], n_pilot: int = 2000) -> pd.DataFrame:
    records = []
    for level in levels:
        fine, coarse = pricer._simulate_level(level, n_pilot, seed=pricer.base_seed + 8081 * level)
        correction = fine - coarse
        records.append(
            {
                "level": level,
                "correction_mean": float(abs(correction.mean())),
                "correction_var": float(correction.var(ddof=1)),
                "cost": float(pricer._cost_for_level(level)),
            }
        )
    return pd.DataFrame.from_records(records)


def estimate_convergence_rates(df: pd.DataFrame) -> dict[str, float]:
    fit_df = df.loc[df["level"] >= 1].copy()
    levels = fit_df["level"].to_numpy(dtype=np.float64)
    mean_vals = np.clip(fit_df["correction_mean"].to_numpy(dtype=np.float64), 1e-14, None)
    var_vals = np.clip(fit_df["correction_var"].to_numpy(dtype=np.float64), 1e-14, None)
    cost_levels = df["level"].to_numpy(dtype=np.float64)
    cost_vals = np.clip(df["cost"].to_numpy(dtype=np.float64), 1e-14, None)

    mean_slope, _ = np.polyfit(levels, np.log2(mean_vals), 1)
    var_slope, _ = np.polyfit(levels, np.log2(var_vals), 1)
    cost_slope, _ = np.polyfit(cost_levels, np.log2(cost_vals), 1)
    return {
        "alpha": float(-mean_slope),
        "beta": float(-var_slope),
        "gamma": float(cost_slope),
    }


def plot_convergence(df: pd.DataFrame, output_path: str | Path) -> None:
    output = Path(output_path)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    metrics = [
        ("correction_mean", r"$|E[\Delta P_\ell]|$"),
        ("correction_var", r"$Var(\Delta P_\ell)$"),
        ("cost", "Cost per sample"),
    ]

    for axis, (column, title) in zip(axes, metrics):
        safe_values = np.clip(df[column].to_numpy(dtype=np.float64), 1e-14, None)
        axis.plot(df["level"], np.log2(safe_values), marker="o")
        axis.set_title(title)
        axis.set_xlabel("Level")
        axis.set_ylabel(f"log2({column})")
        axis.grid(alpha=0.3)

    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
