from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


BackendName = Literal["cpu", "mps", "cuda"]
MethodName = Literal["standard_mc", "qmc", "mlmc", "lsmc"]
ModelName = Literal["gbm", "heston", "bates"]
PayoffName = Literal[
    "european_call",
    "european_put",
    "american_call",
    "american_put",
    "barrier_up_out_call",
    "barrier_down_in_put",
    "asian_arithmetic_call",
    "asian_geometric_call",
    "lookback_fixed_call",
]


class PathsConfig(BaseModel):
    results_dir: str = "results"
    alpha_trace_dir: str = "docs/alpha_engine_trace"


class SimulationConfig(BaseModel):
    seed: int = 42
    n_steps: int = 64
    r: float = 0.05
    S0: float = 100.0
    K: float = 100.0
    T: float = 1.0


class GBMConfig(BaseModel):
    sigma: float = 0.2


class HestonConfig(BaseModel):
    v0: float = 0.04
    kappa: float = 2.0
    theta: float = 0.04
    xi: float = 0.3
    rho: float = -0.7


class BatesConfig(HestonConfig):
    lambda_j: float = 0.1
    mu_j: float = -0.1
    sigma_j: float = 0.15


class ModelsConfig(BaseModel):
    enabled: list[ModelName] = Field(default_factory=lambda: ["gbm", "heston", "bates"])
    gbm: GBMConfig = Field(default_factory=GBMConfig)
    heston: HestonConfig = Field(default_factory=HestonConfig)
    bates: BatesConfig = Field(default_factory=BatesConfig)


class PayoffsConfig(BaseModel):
    enabled: list[PayoffName] = Field(
        default_factory=lambda: [
            "european_call",
            "european_put",
            "barrier_up_out_call",
            "barrier_down_in_put",
            "asian_arithmetic_call",
            "asian_geometric_call",
            "lookback_fixed_call",
        ]
    )
    barrier_H: float = 120.0


class StandardMCConfig(BaseModel):
    use_antithetic: bool = True
    use_control_variate: bool = True


class QMCConfig(BaseModel):
    scramble: bool = True
    use_brownian_bridge: bool = True


class LSMCConfig(BaseModel):
    basis: Literal["polynomial", "laguerre", "chebyshev"] = "polynomial"
    degree: int = Field(default=3, ge=0)
    exercise_dates: int = Field(default=50, ge=1)


class MLMCConfig(BaseModel):
    M: int = 2
    L_max: int = 5
    epsilon: float = 0.03
    pilot_paths: int = 512


class MethodsConfig(BaseModel):
    enabled: list[MethodName] = Field(default_factory=lambda: ["standard_mc", "qmc", "mlmc"])
    standard_mc: StandardMCConfig = Field(default_factory=StandardMCConfig)
    qmc: QMCConfig = Field(default_factory=QMCConfig)
    lsmc: LSMCConfig = Field(default_factory=LSMCConfig)
    mlmc: MLMCConfig = Field(default_factory=MLMCConfig)


class BenchmarkConfig(BaseModel):
    n_paths_list: list[int] = Field(default_factory=lambda: [1024, 4096])
    local_backends: list[BackendName] = Field(default_factory=lambda: ["cpu", "mps"])
    cuda_backends: list[BackendName] = Field(default_factory=lambda: ["cpu", "cuda"])
    require_local_mps: bool = True
    require_cuda_artifact: bool = False


class ConvergenceConfig(BaseModel):
    levels: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4])
    pilot_paths: int = 1024


class P5Config(BaseModel):
    run_name: str = "full_local_matrix"
    paths: PathsConfig = Field(default_factory=PathsConfig)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    payoffs: PayoffsConfig = Field(default_factory=PayoffsConfig)
    methods: MethodsConfig = Field(default_factory=MethodsConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    convergence: ConvergenceConfig = Field(default_factory=ConvergenceConfig)

    def repo_root(self) -> Path:
        return Path(__file__).resolve().parents[2]

    def results_root(self) -> Path:
        path = Path(self.paths.results_dir)
        if not path.is_absolute():
            path = self.repo_root() / path
        return path / self.run_name

    def alpha_trace_root(self) -> Path:
        path = Path(self.paths.alpha_trace_dir)
        if not path.is_absolute():
            path = self.repo_root() / path
        return path


def default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "p5_config.yaml"


def load_config(path: str | Path | None = None) -> P5Config:
    config_path = Path(path) if path is not None else default_config_path()
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Config at {config_path} must be a mapping")
    return P5Config.model_validate(payload)
