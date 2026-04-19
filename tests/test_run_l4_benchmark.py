from __future__ import annotations

from scripts import run_l4_benchmark
from p5.extended_benchmark_grid import build_extended_grid_config


def test_l4_runner_local_mode_smoke(monkeypatch, tmp_path) -> None:
    def tiny_config(_: str) -> dict:
        config = build_extended_grid_config(models=["gbm"], payoffs=["european_call"], n_paths_grid=[128], backends=["cpu"])
        config["methods"] = ["standard"]
        return config

    monkeypatch.setattr(run_l4_benchmark, "build_runtime_config", tiny_config)
    assert run_l4_benchmark.main(["--mode", "local", "--out-dir", str(tmp_path)]) == 0
    assert (tmp_path / "extended_benchmark_grid.csv").exists()
