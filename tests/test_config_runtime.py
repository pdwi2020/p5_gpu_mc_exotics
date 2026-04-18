from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from p5.benchmark import merge_cuda_results, run_local_pipeline
from p5.config import load_config
from p5.gpu_kernels import get_device
from p5.pricing import price_standard_mc_cpu, price_standard_mc_torch, qmc_inputs_cpu


def _write_temp_config(tmp_path: Path, payload: dict) -> Path:
    config_path = tmp_path / "p5_test.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return config_path


def _base_payload(tmp_path: Path) -> dict:
    payload = load_config(Path(__file__).resolve().parents[1] / "configs" / "p5_smoke.yaml").model_dump()
    payload["run_name"] = "pytest_runtime"
    payload["paths"]["results_dir"] = str(tmp_path / "results")
    payload["paths"]["alpha_trace_dir"] = str(tmp_path / "alpha_trace")
    payload["benchmark"]["local_backends"] = ["cpu"]
    payload["benchmark"]["require_local_mps"] = False
    payload["benchmark"]["n_paths_list"] = [64]
    payload["convergence"]["levels"] = [0, 1, 2]
    payload["convergence"]["pilot_paths"] = 64
    payload["methods"]["mlmc"]["pilot_paths"] = 64
    payload["methods"]["mlmc"]["L_max"] = 2
    payload["simulation"]["n_steps"] = 8
    payload["payoffs"]["enabled"] = ["european_call"]
    return payload


def test_load_config_and_paths(tmp_path: Path) -> None:
    payload = _base_payload(tmp_path)
    config_path = _write_temp_config(tmp_path, payload)
    cfg = load_config(config_path)
    assert cfg.run_name == "pytest_runtime"
    assert cfg.results_root() == tmp_path / "results" / "pytest_runtime"
    assert cfg.alpha_trace_root() == tmp_path / "alpha_trace"


def test_run_local_pipeline_creates_artifacts(tmp_path: Path) -> None:
    payload = _base_payload(tmp_path)
    payload["models"]["enabled"] = ["gbm", "heston", "bates"]
    config_path = _write_temp_config(tmp_path, payload)
    cfg = load_config(config_path)
    run_root = run_local_pipeline(cfg)

    assert (run_root / "local" / "benchmark.csv").exists()
    assert (run_root / "convergence.csv").exists()
    assert (run_root / "summary.json").exists()
    assert (run_root / "price_accuracy_table.csv").exists()
    assert (run_root / "speedup_summary.json").exists()
    assert (cfg.alpha_trace_root() / "blueprint.json").exists()
    assert (cfg.alpha_trace_root() / "ambiguity_log.md").exists()

    benchmark_df = pd.read_csv(run_root / "local" / "benchmark.csv")
    assert set(benchmark_df["model"]) == {"gbm", "heston", "bates"}
    assert set(benchmark_df["method"]) == {"standard_mc", "qmc", "mlmc"}
    assert set(benchmark_df["backend"]) == {"cpu"}


def test_merge_cuda_results_uses_shared_schema(tmp_path: Path) -> None:
    payload = _base_payload(tmp_path)
    config_path = _write_temp_config(tmp_path, payload)
    cfg = load_config(config_path)
    run_root = run_local_pipeline(cfg)

    local_df = pd.read_csv(run_root / "local" / "benchmark.csv")
    cuda_dir = run_root / "cuda"
    cuda_dir.mkdir(parents=True, exist_ok=True)

    remote_cpu = local_df.copy()
    remote_cpu["run_target"] = "cuda"
    remote_cpu["backend"] = "cpu"
    remote_cpu["time_sec"] = remote_cpu["time_sec"] * 1.2

    remote_cuda = local_df.copy()
    remote_cuda["run_target"] = "cuda"
    remote_cuda["backend"] = "cuda"
    remote_cuda["time_sec"] = remote_cuda["time_sec"] * 0.6

    pd.concat([remote_cpu, remote_cuda], ignore_index=True).to_csv(cuda_dir / "benchmark.csv", index=False)
    merge_cuda_results(cfg, cuda_dir=cuda_dir)

    merged = pd.read_csv(run_root / "benchmark_merged.csv")
    summary = json.loads((run_root / "summary.json").read_text(encoding="utf-8"))
    assert {"local", "cuda"} <= set(merged["run_target"])
    assert summary["speedup_summary"]["remote_cuda_vs_cpu"]["mean_speedup"] is not None


def test_bates_qmc_inputs_cover_jump_dimensions(tmp_path: Path) -> None:
    payload = _base_payload(tmp_path)
    payload["simulation"]["n_steps"] = 6
    config_path = _write_temp_config(tmp_path, payload)
    cfg = load_config(config_path)
    normals, jumps = qmc_inputs_cpu(cfg, "bates", n_paths=32, seed=19)
    assert normals.shape == (32, 6, 2)
    assert jumps is not None
    assert jumps.shape == (32, 6)


def test_mps_standard_mc_matches_cpu_when_available(tmp_path: Path) -> None:
    if get_device("mps").type != "mps":
        return
    payload = _base_payload(tmp_path)
    config_path = _write_temp_config(tmp_path, payload)
    cfg = load_config(config_path)
    cpu = price_standard_mc_cpu(cfg, "gbm", "european_call", n_paths=256, seed=31)
    mps = price_standard_mc_torch(cfg, "gbm", "european_call", n_paths=256, seed=31, backend="mps")
    assert abs(cpu.price - mps.price) <= 2.0
