from __future__ import annotations

import math

import pandas as pd

from p5.extended_benchmark_grid import build_extended_grid_config, run_extended_grid, summarize_extended_grid


def test_build_extended_grid_config_default_includes_bates_and_hhw() -> None:
    config = build_extended_grid_config()
    assert config["models"] == ["gbm", "heston", "bates", "hhw"]
    assert "sobol" in config["methods"]


def test_run_extended_grid_smoke(tmp_path) -> None:
    config = build_extended_grid_config(models=["gbm"], payoffs=["european_call"], n_paths_grid=[256, 1024], backends=["cpu"])
    config["methods"] = ["standard"]
    df = run_extended_grid(config, tmp_path)
    assert len(df) == 2
    assert set(df["model"]) == {"gbm"}
    assert set(df["payoff"]) == {"european_call"}
    assert set(df["method"]) == {"standard"}
    assert set(df["backend"]) == {"cpu"}
    assert (tmp_path / "extended_benchmark_grid.csv").exists()
    assert (tmp_path / "extended_benchmark_convergence.png").exists()


def test_run_extended_grid_bates_smoke(tmp_path) -> None:
    config = build_extended_grid_config(models=["bates"], payoffs=["european_call"], n_paths_grid=[1024], backends=["cpu"])
    config["methods"] = ["standard"]
    df = run_extended_grid(config, tmp_path)
    row = df.iloc[0]
    assert row["model"] == "bates"
    assert row["payoff"] == "european_call"
    assert row["abs_error"] < 0.5


def test_summarize_aggregates_per_model_method_backend() -> None:
    df = pd.DataFrame(
        [
            {"model": "gbm", "method": "standard", "backend": "cpu", "n_paths": 100, "runtime_s": 2.0, "abs_error": 0.3},
            {"model": "gbm", "method": "standard", "backend": "cpu", "n_paths": 300, "runtime_s": 4.0, "abs_error": 0.1},
            {"model": "bates", "method": "sobol", "backend": "cuda", "n_paths": 400, "runtime_s": 2.0, "abs_error": 0.2},
        ]
    )
    summary = summarize_extended_grid(df)
    keyed = {(row["model"], row["method"], row["backend"]): row for row in summary["aggregates"]}
    assert summary["rows"] == 3
    assert math.isclose(keyed[("gbm", "standard", "cpu")]["median_runtime_s"], 3.0)
    assert math.isclose(keyed[("gbm", "standard", "cpu")]["median_abs_error"], 0.2)
    assert math.isclose(keyed[("gbm", "standard", "cpu")]["samples_per_second"], 400 / 6.0)
    assert math.isclose(keyed[("bates", "sobol", "cuda")]["samples_per_second"], 200.0)
