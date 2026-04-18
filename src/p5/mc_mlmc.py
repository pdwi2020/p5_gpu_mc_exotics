from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from p5 import models, payoffs


def _fit_rate(levels: np.ndarray, values: np.ndarray, base: int, decay: bool) -> tuple[float, float]:
    safe = np.clip(np.asarray(values, dtype=np.float64), 1e-14, None)
    slope, intercept = np.polyfit(levels.astype(np.float64), np.log(safe), 1)
    rate = (-slope if decay else slope) / math.log(base)
    constant = float(math.exp(intercept))
    return float(rate), constant


@dataclass
class _PilotLevelStats:
    level: int
    correction_mean: float
    correction_var: float
    cost: float


class MLMCPricer:
    def __init__(
        self,
        model_type: str,
        payoff_type: str,
        model_params: dict,
        payoff_params: dict,
        M: int = 2,
        L_max: int = 6,
    ) -> None:
        self.model_type = model_type.lower()
        self.payoff_type = payoff_type
        self.model_params = dict(model_params)
        self.payoff_params = dict(payoff_params)
        self.M = M
        self.L_max = L_max
        self.base_seed = int(self.model_params.get("seed", 42))
        self._pilot_df: pd.DataFrame | None = None
        self._pilot_rates: dict[str, float] | None = None
        self._bias_constant = 1.0

        if not hasattr(payoffs, payoff_type):
            raise ValueError(f"Unknown payoff_type: {payoff_type}")
        self.payoff_fn: Callable[..., np.ndarray] = getattr(payoffs, payoff_type)

    def _base_n_steps(self) -> int:
        return max(1, int(self.model_params.get("n_steps", 1)))

    def _steps_for_level(self, level: int) -> int:
        return self._base_n_steps() * (self.M**level)

    def _cost_for_level(self, level: int) -> float:
        return float(self._steps_for_level(level))

    def _gbm_sigma(self) -> float:
        if "sigma" in self.model_params:
            return float(self.model_params["sigma"])
        return math.sqrt(float(self.model_params.get("v0", 0.04)))

    def _simulate_gbm_euler(self, normals: np.ndarray) -> np.ndarray:
        S0 = float(self.model_params["S0"])
        r = float(self.model_params["r"])
        sigma = self._gbm_sigma()
        T = float(self.model_params["T"])
        n_paths, n_steps = normals.shape
        dt = T / n_steps
        sqrt_dt = math.sqrt(dt)
        paths = np.empty((n_paths, n_steps + 1), dtype=np.float64)
        paths[:, 0] = S0
        for step in range(n_steps):
            increment = 1.0 + r * dt + sigma * sqrt_dt * normals[:, step]
            paths[:, step + 1] = np.maximum(paths[:, step] * increment, 1e-12)
        return paths

    def _simulate_from_coupled_inputs(
        self,
        n_steps: int,
        n_paths: int,
        seed: int | None,
        normals: np.ndarray,
        jump_log_returns: np.ndarray | None = None,
    ) -> np.ndarray:
        common_params = {
            "S0": float(self.model_params["S0"]),
            "T": float(self.model_params["T"]),
            "n_steps": n_steps,
            "n_paths": n_paths,
            "seed": seed,
        }
        if self.model_type == "gbm":
            return self._simulate_gbm_euler(normals)
        if self.model_type == "heston":
            paths, _ = models.simulate_heston(
                **common_params,
                v0=float(self.model_params["v0"]),
                r=float(self.model_params["r"]),
                kappa=float(self.model_params["kappa"]),
                theta=float(self.model_params["theta"]),
                xi=float(self.model_params["xi"]),
                rho=float(self.model_params["rho"]),
                normals=normals,
            )
            return paths
        if self.model_type == "bates":
            return models.simulate_bates(
                **common_params,
                v0=float(self.model_params["v0"]),
                r=float(self.model_params["r"]),
                kappa=float(self.model_params["kappa"]),
                theta=float(self.model_params["theta"]),
                xi=float(self.model_params["xi"]),
                rho=float(self.model_params["rho"]),
                lambda_j=float(self.model_params["lambda_j"]),
                mu_j=float(self.model_params["mu_j"]),
                sigma_j=float(self.model_params["sigma_j"]),
                normals=normals,
                jump_log_returns=jump_log_returns,
            )
        raise ValueError(f"Unsupported model_type: {self.model_type}")

    def _coupled_inputs(
        self,
        level: int,
        n_paths: int,
        seed: int | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        rng = np.random.default_rng(seed)
        n_steps_fine = self._steps_for_level(level)
        n_steps_coarse = self._steps_for_level(level - 1)

        if self.model_type == "gbm":
            fine = rng.standard_normal((n_paths, n_steps_fine))
            coarse = fine.reshape(n_paths, n_steps_coarse, self.M).sum(axis=2) / math.sqrt(self.M)
            return fine, coarse, None, None

        fine = rng.standard_normal((n_paths, n_steps_fine, 2))
        coarse = fine.reshape(n_paths, n_steps_coarse, self.M, 2).sum(axis=2) / math.sqrt(self.M)

        if self.model_type != "bates":
            return fine, coarse, None, None

        dt_fine = float(self.model_params["T"]) / n_steps_fine
        jump_counts = rng.poisson(float(self.model_params["lambda_j"]) * dt_fine, size=(n_paths, n_steps_fine))
        jump_normals = rng.standard_normal((n_paths, n_steps_fine))
        jump_fine = (
            jump_counts * float(self.model_params["mu_j"])
            + np.sqrt(jump_counts) * float(self.model_params["sigma_j"]) * jump_normals
        )
        jump_coarse = jump_fine.reshape(n_paths, n_steps_coarse, self.M).sum(axis=2)
        return fine, coarse, jump_fine, jump_coarse

    def _simulate_level(self, l: int, n_paths: int, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if l < 0 or l > self.L_max:
            raise ValueError(f"Level {l} outside [0, {self.L_max}]")

        seed = self.base_seed if seed is None else seed
        if l == 0:
            n_steps = self._steps_for_level(0)
            rng = np.random.default_rng(seed)
            if self.model_type == "gbm":
                fine_paths = self._simulate_gbm_euler(rng.standard_normal((n_paths, n_steps)))
            elif self.model_type == "heston":
                fine_paths, _ = models.simulate_heston(
                    S0=float(self.model_params["S0"]),
                    v0=float(self.model_params["v0"]),
                    r=float(self.model_params["r"]),
                    kappa=float(self.model_params["kappa"]),
                    theta=float(self.model_params["theta"]),
                    xi=float(self.model_params["xi"]),
                    rho=float(self.model_params["rho"]),
                    T=float(self.model_params["T"]),
                    n_steps=n_steps,
                    n_paths=n_paths,
                    seed=seed,
                    normals=rng.standard_normal((n_paths, n_steps, 2)),
                )
            elif self.model_type == "bates":
                normals = rng.standard_normal((n_paths, n_steps, 2))
                counts = rng.poisson(
                    float(self.model_params["lambda_j"]) * float(self.model_params["T"]) / n_steps,
                    size=(n_paths, n_steps),
                )
                jump_normals = rng.standard_normal((n_paths, n_steps))
                jump_log = (
                    counts * float(self.model_params["mu_j"])
                    + np.sqrt(counts) * float(self.model_params["sigma_j"]) * jump_normals
                )
                fine_paths = models.simulate_bates(
                    S0=float(self.model_params["S0"]),
                    v0=float(self.model_params["v0"]),
                    r=float(self.model_params["r"]),
                    kappa=float(self.model_params["kappa"]),
                    theta=float(self.model_params["theta"]),
                    xi=float(self.model_params["xi"]),
                    rho=float(self.model_params["rho"]),
                    lambda_j=float(self.model_params["lambda_j"]),
                    mu_j=float(self.model_params["mu_j"]),
                    sigma_j=float(self.model_params["sigma_j"]),
                    T=float(self.model_params["T"]),
                    n_steps=n_steps,
                    n_paths=n_paths,
                    seed=seed,
                    normals=normals,
                    jump_log_returns=jump_log,
                )
            else:
                raise ValueError(f"Unsupported model_type: {self.model_type}")
            P_fine = self.payoff_fn(fine_paths, **self.payoff_params)
            return np.asarray(P_fine, dtype=np.float64), np.zeros(n_paths, dtype=np.float64)

        fine_normals, coarse_normals, jump_fine, jump_coarse = self._coupled_inputs(l, n_paths, seed)
        fine_paths = self._simulate_from_coupled_inputs(
            self._steps_for_level(l),
            n_paths,
            seed,
            fine_normals,
            jump_fine,
        )
        coarse_paths = self._simulate_from_coupled_inputs(
            self._steps_for_level(l - 1),
            n_paths,
            seed,
            coarse_normals,
            jump_coarse,
        )
        P_fine = np.asarray(self.payoff_fn(fine_paths, **self.payoff_params), dtype=np.float64)
        P_coarse = np.asarray(self.payoff_fn(coarse_paths, **self.payoff_params), dtype=np.float64)
        return P_fine, P_coarse

    def estimate_rates(self, n_pilot: int = 1000) -> dict[str, float]:
        stats: list[_PilotLevelStats] = []
        for level in range(self.L_max + 1):
            fine, coarse = self._simulate_level(level, n_pilot, seed=self.base_seed + 7919 * level)
            correction = fine - coarse
            stats.append(
                _PilotLevelStats(
                    level=level,
                    correction_mean=float(abs(correction.mean())),
                    correction_var=float(correction.var(ddof=1)),
                    cost=self._cost_for_level(level),
                )
            )

        df = pd.DataFrame([item.__dict__ for item in stats])
        fit_df = df.loc[df["level"] >= 1].copy()
        alpha, alpha_const = _fit_rate(
            fit_df["level"].to_numpy(),
            fit_df["correction_mean"].to_numpy(),
            self.M,
            decay=True,
        )
        beta, _ = _fit_rate(
            fit_df["level"].to_numpy(),
            fit_df["correction_var"].to_numpy(),
            self.M,
            decay=True,
        )
        gamma, _ = _fit_rate(
            df["level"].to_numpy(),
            df["cost"].to_numpy(),
            self.M,
            decay=False,
        )

        self._pilot_df = df
        self._pilot_rates = {"alpha": alpha, "beta": beta, "gamma": gamma}
        self._bias_constant = alpha_const
        return dict(self._pilot_rates)

    def optimal_n_levels(self, epsilon: float, alpha: float, beta: float, gamma: float) -> dict[int, int]:
        if alpha <= 0.0:
            L = self.L_max
        else:
            L = 0
            target_bias = epsilon / math.sqrt(2.0)
            while L < self.L_max and self._bias_constant * (self.M ** (-alpha * L)) > target_bias:
                L += 1

        levels = np.arange(L + 1)
        if self._pilot_df is not None:
            pilot = self._pilot_df.set_index("level")
            variances = np.array(
                [max(float(pilot.loc[level, "correction_var"]), 1e-12) for level in levels],
                dtype=np.float64,
            )
            costs = np.array([float(pilot.loc[level, "cost"]) for level in levels], dtype=np.float64)
        else:
            variances = self.M ** (-beta * levels)
            costs = self.M ** (gamma * levels)

        total = np.sum(np.sqrt(variances * costs))
        allocations = {}
        for level, var, cost in zip(levels, variances, costs):
            n_level = math.ceil(2.0 * epsilon**-2 * total * math.sqrt(var / cost))
            allocations[int(level)] = max(32, n_level)
        return allocations

    def price(self, epsilon: float = 0.01) -> tuple[float, float, float, dict]:
        if self._pilot_rates is None:
            rates = self.estimate_rates()
        else:
            rates = dict(self._pilot_rates)

        allocations = self.optimal_n_levels(
            epsilon=epsilon,
            alpha=rates["alpha"],
            beta=rates["beta"],
            gamma=rates["gamma"],
        )

        estimate = 0.0
        total_variance = 0.0
        total_cost = 0.0
        level_details: dict[int, dict[str, float]] = {}

        for level, n_paths in allocations.items():
            fine, coarse = self._simulate_level(level, n_paths, seed=self.base_seed + 104_729 * level)
            correction = fine - coarse
            mean = float(correction.mean())
            var = float(correction.var(ddof=1))
            cost = self._cost_for_level(level) * n_paths
            estimate += mean
            total_variance += var / n_paths
            total_cost += cost
            level_details[level] = {
                "n_paths": int(n_paths),
                "correction_mean": mean,
                "correction_var": var,
                "cost": float(cost),
            }

        stderr = math.sqrt(max(total_variance, 0.0))
        details = {
            "rates": rates,
            "allocations": allocations,
            "levels": level_details,
        }
        return float(estimate), float(stderr), float(total_cost), details
