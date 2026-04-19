from __future__ import annotations

import json

from p5.qmc_convergence_study import main, run_study


def test_qmc_convergence_smoke(tmp_path) -> None:
    out_dir = tmp_path / "qmc"
    exit_code = main(
        [
            "--out-dir",
            str(out_dir),
            "--models",
            "gbm",
            "--payoffs",
            "european_call",
            "--n-paths",
            "1024,4096",
            "--repeats",
            "2",
            "--seed",
            "42",
        ]
    )
    assert exit_code == 0
    assert (out_dir / "qmc_convergence.csv").exists()
    assert (out_dir / "qmc_convergence.png").exists()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert "gbm::european_call" in summary


def test_sobol_lower_variance_than_pseudo_for_european_call(tmp_path) -> None:
    frame, _ = run_study(
        tmp_path / "qmc",
        models=["gbm"],
        payoffs=["european_call"],
        n_paths_list=[8192],
        repeats=4,
        seed=42,
    )
    subset = frame.set_index("method")
    assert float(subset.loc["sobol", "rmse"]) <= 0.85 * float(subset.loc["pseudo", "rmse"])
