from __future__ import annotations

import inspect
import math
import time
from typing import Any, Callable

import numpy as np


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


def price_mc(
    model_fn: Callable[..., Any],
    payoff_fn: Callable[[np.ndarray], np.ndarray],
    n_paths: int,
    seed: int = 42,
) -> tuple[float, float, float]:
    start = time.perf_counter()
    output = _call_with_supported_kwargs(
        model_fn,
        n_paths=n_paths,
        seed=seed,
        antithetic=True,
    )
    paths = _extract_paths(output)
    payoffs = np.asarray(payoff_fn(paths), dtype=np.float64)
    elapsed = time.perf_counter() - start
    price = float(payoffs.mean())
    stderr = float(payoffs.std(ddof=1) / math.sqrt(len(payoffs)))
    return price, stderr, elapsed


def control_variate_price(
    model_fn: Callable[..., Any],
    exotic_payoff_fn: Callable[[np.ndarray], np.ndarray],
    control_payoff_fn: Callable[[np.ndarray], np.ndarray],
    control_true_price: float,
    n_paths: int,
    seed: int = 42,
) -> tuple[float, float, float]:
    start = time.perf_counter()
    output = _call_with_supported_kwargs(
        model_fn,
        n_paths=n_paths,
        seed=seed,
        antithetic=True,
    )
    paths = _extract_paths(output)
    exotic = np.asarray(exotic_payoff_fn(paths), dtype=np.float64)
    control = np.asarray(control_payoff_fn(paths), dtype=np.float64)
    variance = control.var(ddof=1)
    beta = 0.0 if variance == 0.0 else np.cov(exotic, control, ddof=1)[0, 1] / variance
    adjusted = exotic - beta * (control - control_true_price)
    elapsed = time.perf_counter() - start
    price = float(adjusted.mean())
    stderr = float(adjusted.std(ddof=1) / math.sqrt(len(adjusted)))
    return price, stderr, elapsed
