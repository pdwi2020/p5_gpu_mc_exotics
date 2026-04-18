from __future__ import annotations

import inspect
import math
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.stats import norm, qmc

from p5.mc_standard import price_mc


def sobol_normal(n_paths: int, n_dims: int, seed: int = 42) -> np.ndarray:
    engine = qmc.Sobol(d=n_dims, scramble=True, seed=seed)
    if n_paths > 0 and (n_paths & (n_paths - 1)) == 0:
        uniforms = engine.random_base2(int(math.log2(n_paths)))
    else:
        m = int(math.ceil(math.log2(max(n_paths, 2))))
        uniforms = engine.random_base2(m)[:n_paths]
    clipped = np.clip(uniforms, 1e-12, 1.0 - 1e-12)
    return norm.ppf(clipped)


def _call_with_supported_kwargs(fn: Callable[..., Any], **kwargs: Any) -> Any:
    signature = inspect.signature(fn)
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if accepts_kwargs:
        return fn(**kwargs)
    filtered = {key: value for key, value in kwargs.items() if key in signature.parameters}
    return fn(**filtered)


def _extract_paths(simulation_output: Any) -> np.ndarray:
    if isinstance(simulation_output, tuple):
        return np.asarray(simulation_output[0], dtype=np.float64)
    return np.asarray(simulation_output, dtype=np.float64)


def price_qmc(
    model_fn_sobol: Callable[..., Any],
    payoff_fn: Callable[[np.ndarray], np.ndarray],
    n_paths: int,
) -> tuple[float, float]:
    output = _call_with_supported_kwargs(model_fn_sobol, n_paths=n_paths, seed=42)
    paths = _extract_paths(output)
    payoffs = np.asarray(payoff_fn(paths), dtype=np.float64)
    price = float(payoffs.mean())
    stderr = float(payoffs.std(ddof=1) / math.sqrt(len(payoffs)))
    return price, stderr


def convergence_comparison(
    model_fn: Callable[..., Any],
    payoff_fn: Callable[[np.ndarray], np.ndarray],
    model_fn_sobol: Callable[..., Any],
    payoff_fn_sobol: Callable[[np.ndarray], np.ndarray],
    n_paths_list: list[int],
) -> pd.DataFrame:
    records: list[dict[str, float | int | str]] = []
    for n_paths in n_paths_list:
        mc_price, mc_stderr, _ = price_mc(model_fn, payoff_fn, n_paths=n_paths, seed=42)
        qmc_price, qmc_stderr = price_qmc(model_fn_sobol, payoff_fn_sobol, n_paths=n_paths)
        records.extend(
            [
                {
                    "method": "mc",
                    "n_paths": n_paths,
                    "price": mc_price,
                    "stderr": mc_stderr,
                },
                {
                    "method": "qmc",
                    "n_paths": n_paths,
                    "price": qmc_price,
                    "stderr": qmc_stderr,
                },
            ]
        )
    return pd.DataFrame.from_records(records)
