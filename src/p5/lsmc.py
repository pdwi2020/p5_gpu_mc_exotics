from __future__ import annotations

"""Longstaff-Schwartz least-squares Monte Carlo for American options.

This module implements the regression-based backward induction method from
Longstaff and Schwartz (2001), "Valuing American Options by Simulation: A
Simple Least-Squares Approach", Review of Financial Studies 14(1), 113-147.
"""

from typing import Callable, Literal, TypeAlias

import numpy as np
import torch
from numpy.polynomial import chebyshev, laguerre, polynomial
from numpy.typing import NDArray


BasisName = Literal["polynomial", "laguerre", "chebyshev"]
NumpyArray: TypeAlias = NDArray[np.float64]
PathLike: TypeAlias = NumpyArray | torch.Tensor
PayoffFn: TypeAlias = Callable[[PathLike], PathLike]


def _validate_inputs(paths: PathLike, payoffs: PathLike, discount_factor: float, basis: BasisName, degree: int) -> None:
    if basis not in {"polynomial", "laguerre", "chebyshev"}:
        raise ValueError(f"Unsupported basis '{basis}'")
    if degree < 0:
        raise ValueError("degree must be non-negative")
    if not np.isfinite(discount_factor) or discount_factor <= 0.0:
        raise ValueError("discount_factor must be a positive finite scalar")
    if paths.ndim != 2:
        raise ValueError(f"paths must be 2D, received shape {tuple(paths.shape)}")
    expected = (paths.shape[1] - 1, paths.shape[0])
    if payoffs.ndim != 2 or tuple(payoffs.shape) != expected:
        raise ValueError(
            "payoff_fn must return undiscounted per-step payoffs with shape "
            f"{expected}, received {tuple(payoffs.shape)}"
        )


def _normalize_numpy(spots: NumpyArray, basis: BasisName) -> NumpyArray:
    if spots.size == 0:
        return spots
    if basis == "laguerre":
        scale = max(float(np.mean(np.abs(spots))), 1.0)
        return np.clip(spots / scale, 0.0, None)
    centered = spots - float(spots.mean())
    scale = max(float(np.std(centered, ddof=0)), 1.0)
    normalized = centered / scale
    if basis == "chebyshev":
        bound = max(float(np.max(np.abs(normalized))), 1.0)
        normalized = np.clip(normalized / bound, -1.0, 1.0)
    return normalized


def _normalize_torch(spots: torch.Tensor, basis: BasisName) -> torch.Tensor:
    if spots.numel() == 0:
        return spots
    if basis == "laguerre":
        scale = torch.clamp(spots.abs().mean(), min=1.0)
        return torch.clamp(spots / scale, min=0.0)
    centered = spots - spots.mean()
    scale = torch.clamp(centered.square().mean().sqrt(), min=1.0)
    normalized = centered / scale
    if basis == "chebyshev":
        bound = torch.clamp(normalized.abs().max(), min=1.0)
        normalized = torch.clamp(normalized / bound, min=-1.0, max=1.0)
    return normalized


def _design_matrix_numpy(spots: NumpyArray, basis: BasisName, degree: int) -> NumpyArray:
    normalized = _normalize_numpy(np.asarray(spots, dtype=np.float64), basis)
    if basis == "polynomial":
        return polynomial.polyvander(normalized, degree).astype(np.float64, copy=False)
    if basis == "laguerre":
        return laguerre.lagvander(normalized, degree).astype(np.float64, copy=False)
    return chebyshev.chebvander(normalized, degree).astype(np.float64, copy=False)


def _design_matrix_torch(spots: torch.Tensor, basis: BasisName, degree: int) -> torch.Tensor:
    normalized = _normalize_torch(spots, basis)
    ones = torch.ones_like(normalized)
    columns = [ones]
    if degree == 0:
        return torch.stack(columns, dim=1)

    if basis == "polynomial":
        columns.append(normalized)
        for _ in range(2, degree + 1):
            columns.append(columns[-1] * normalized)
        return torch.stack(columns, dim=1)

    if basis == "laguerre":
        columns.append(ones - normalized)
        for n in range(2, degree + 1):
            columns.append((((2 * n - 1) - normalized) * columns[-1] - (n - 1) * columns[-2]) / float(n))
        return torch.stack(columns, dim=1)

    columns.append(normalized)
    for _ in range(2, degree + 1):
        columns.append(2.0 * normalized * columns[-1] - columns[-2])
    return torch.stack(columns, dim=1)


def _fit_continuation_numpy(spots: NumpyArray, targets: NumpyArray, basis: BasisName, degree: int) -> NumpyArray:
    if targets.size == 0:
        return targets
    max_degree = min(degree, max(targets.size - 1, 0))
    for current_degree in range(max_degree, -1, -1):
        design = _design_matrix_numpy(spots, basis, current_degree)
        coeffs, _, rank, _ = np.linalg.lstsq(design, targets, rcond=None)
        if rank < design.shape[1] and current_degree > 0:
            continue
        return np.maximum(design @ coeffs, 0.0)
def _fit_continuation_torch(spots: torch.Tensor, targets: torch.Tensor, basis: BasisName, degree: int) -> torch.Tensor:
    if targets.numel() == 0:
        return targets
    if spots.device.type == "mps":
        fitted = _fit_continuation_numpy(spots.detach().cpu().numpy().astype(np.float64, copy=False), targets.detach().cpu().numpy().astype(np.float64, copy=False), basis=basis, degree=degree)
        return torch.as_tensor(fitted, device=spots.device, dtype=spots.dtype)

    max_degree = min(degree, max(int(targets.numel()) - 1, 0))
    for current_degree in range(max_degree, -1, -1):
        design = _design_matrix_torch(spots, basis, current_degree)
        rank = int(torch.linalg.matrix_rank(design).item())
        if rank < design.shape[1] and current_degree > 0:
            continue
        solution = torch.linalg.lstsq(design, targets.unsqueeze(1)).solution.squeeze(1)
        return torch.clamp(design @ solution, min=0.0)

def _lsmc_cashflows_numpy(payoff_fn: PayoffFn, paths: NumpyArray, discount_factor: float, basis: BasisName, degree: int) -> NumpyArray:
    if paths.ndim != 2:
        raise ValueError(f"paths must be 2D, received shape {tuple(paths.shape)}")
    payoffs = np.asarray(payoff_fn(paths), dtype=np.float64)
    _validate_inputs(paths, payoffs, discount_factor, basis, degree)

    continuation_values = payoffs[-1].copy()
    for step in range(payoffs.shape[0] - 2, -1, -1):
        discounted_future = discount_factor * continuation_values
        immediate = payoffs[step]
        in_the_money = immediate > 0.0
        if not np.any(in_the_money):
            continuation_values = discounted_future
            continue

        fitted = _fit_continuation_numpy(spots=np.asarray(paths[in_the_money, step + 1], dtype=np.float64), targets=np.asarray(discounted_future[in_the_money], dtype=np.float64), basis=basis, degree=degree)
        exercise = np.zeros_like(in_the_money, dtype=bool)
        exercise[in_the_money] = immediate[in_the_money] > fitted
        continuation_values = discounted_future
        continuation_values[exercise] = immediate[exercise]

    return discount_factor * continuation_values


def _lsmc_cashflows_torch(payoff_fn: PayoffFn, paths: torch.Tensor, discount_factor: float, basis: BasisName, degree: int) -> torch.Tensor:
    if paths.ndim != 2:
        raise ValueError(f"paths must be 2D, received shape {tuple(paths.shape)}")
    payoffs = payoff_fn(paths)
    if not isinstance(payoffs, torch.Tensor):
        payoffs = torch.as_tensor(payoffs, device=paths.device, dtype=paths.dtype)
    else:
        payoffs = payoffs.to(device=paths.device, dtype=paths.dtype)
    _validate_inputs(paths, payoffs, discount_factor, basis, degree)

    continuation_values = payoffs[-1].clone()
    for step in range(payoffs.shape[0] - 2, -1, -1):
        discounted_future = discount_factor * continuation_values
        immediate = payoffs[step]
        in_the_money = immediate > 0.0
        if not bool(in_the_money.any().item()):
            continuation_values = discounted_future
            continue

        fitted = _fit_continuation_torch(spots=paths[in_the_money, step + 1], targets=discounted_future[in_the_money], basis=basis, degree=degree)
        exercise = torch.zeros_like(in_the_money, dtype=torch.bool)
        exercise[in_the_money] = immediate[in_the_money] > fitted
        continuation_values = discounted_future
        continuation_values[exercise] = immediate[exercise]

    return discount_factor * continuation_values


def lsmc_cashflows(payoff_fn: PayoffFn, paths: PathLike, discount_factor: float, basis: BasisName = "polynomial", degree: int = 3) -> PathLike:
    """Return pathwise discounted cashflows from discrete-time LSMC exercise."""
    if isinstance(paths, torch.Tensor):
        return _lsmc_cashflows_torch(payoff_fn, paths, discount_factor, basis, degree)
    return _lsmc_cashflows_numpy(payoff_fn, np.asarray(paths, dtype=np.float64), discount_factor, basis, degree)


def lsmc_american_price(payoff_fn: PayoffFn, paths: PathLike, discount_factor: float, basis: BasisName = "polynomial", degree: int = 3) -> float:
    """Price a discretely exercisable American option with Longstaff-Schwartz."""
    cashflows = lsmc_cashflows(payoff_fn, paths, discount_factor, basis=basis, degree=degree)
    if isinstance(cashflows, torch.Tensor):
        return float(cashflows.mean().item())
    return float(np.mean(cashflows))
