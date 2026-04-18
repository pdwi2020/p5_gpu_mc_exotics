from __future__ import annotations

import inspect
import math
from typing import Callable, Mapping

import pandas as pd
import torch


TensorParams = Mapping[str, torch.Tensor]
FloatParams = Mapping[str, float]

_DEFAULT_GREEKS = ("delta", "vega", "rho", "theta")
_GREEK_TO_PARAM = {
    "delta": ("spot", "S0"),
    "gamma": ("spot", "S0"),
    "vega": ("sigma",),
    "rho": ("r",),
    "theta": ("T",),
}


def _standard_normal_from_sobol(n_paths: int, n_steps: int, seed: int) -> torch.Tensor:
    engine = torch.quasirandom.SobolEngine(dimension=n_steps, scramble=True, seed=seed)
    uniforms = torch.clamp(engine.draw(n_paths, dtype=torch.float64), 1e-12, 1.0 - 1e-12)
    return math.sqrt(2.0) * torch.erfinv(2.0 * uniforms - 1.0)


def _coerce_params(params: Mapping[str, float | torch.Tensor], requires_grad: bool) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for name, value in params.items():
        if isinstance(value, torch.Tensor):
            tensor = value.detach().clone().to(dtype=torch.float64)
        else:
            tensor = torch.tensor(float(value), dtype=torch.float64)
        tensor.requires_grad_(requires_grad)
        tensors[name] = tensor
    return tensors


def _lookup_param_key(params: Mapping[str, object], greek: str) -> str:
    aliases = _GREEK_TO_PARAM.get(greek.lower())
    if aliases is None:
        supported = ", ".join(sorted(_GREEK_TO_PARAM))
        raise ValueError(f"Unsupported greek '{greek}'. Supported values: {supported}")
    for alias in aliases:
        if alias in params:
            return alias
    raise ValueError(f"Missing parameter for greek '{greek}'. Expected one of: {', '.join(aliases)}")


def _call_payoff(payoff_fn_torch: Callable, paths: torch.Tensor, params: TensorParams) -> torch.Tensor:
    signature = inspect.signature(payoff_fn_torch)
    positional = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    accepts_kwargs = any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values())
    if len(positional) >= 2:
        return payoff_fn_torch(paths, params)
    if accepts_kwargs or "params" in signature.parameters:
        return payoff_fn_torch(paths=paths, params=params)
    return payoff_fn_torch(paths)


def build_differentiable_gbm_pricer(
    payoff_fn_torch: Callable,
    n_paths: int,
    n_steps: int = 1,
    seed: int = 42,
) -> Callable[[TensorParams], torch.Tensor]:
    """Build a differentiable discounted GBM pricer with fixed reparameterized normal samples.

    The supplied payoff function should return the undiscounted per-path payoff vector.
    """

    if n_paths <= 0:
        raise ValueError(f"n_paths must be positive, received {n_paths}")
    if n_steps <= 0:
        raise ValueError(f"n_steps must be positive, received {n_steps}")

    base_normals = _standard_normal_from_sobol(n_paths=n_paths, n_steps=n_steps, seed=seed)

    def pricer(params: Mapping[str, float | torch.Tensor]) -> torch.Tensor:
        spot_key = "spot" if "spot" in params else "S0"
        if spot_key not in params:
            raise ValueError("params must contain 'spot' or 'S0'")
        if "sigma" not in params or "r" not in params or "T" not in params:
            raise ValueError("params must contain 'sigma', 'r', and 'T'")

        spot = params[spot_key]
        sigma = params["sigma"]
        r = params["r"]
        T = params["T"]
        if not all(isinstance(value, torch.Tensor) for value in (spot, sigma, r, T)):
            raise ValueError("pricer expects torch.Tensor parameters")

        device = spot.device
        dtype = spot.dtype
        normals = base_normals.to(device=device, dtype=dtype)
        dt = T / n_steps
        growth = torch.exp((r - 0.5 * sigma.square()) * dt + sigma * torch.sqrt(dt) * normals)
        prefix = spot.reshape(1, 1).expand(n_paths, 1)
        paths = torch.cat([prefix, spot * torch.cumprod(growth, dim=1)], dim=1)
        raw_payoffs = _call_payoff(payoff_fn_torch, paths, params)
        if raw_payoffs.ndim == 0:
            undiscounted_price = raw_payoffs
        else:
            undiscounted_price = raw_payoffs.mean()
        return torch.exp(-r * T) * undiscounted_price

    return pricer


def aad_price_and_greeks(
    paths_fn: Callable[[TensorParams], torch.Tensor],
    params: dict[str, float],
    greeks: list[str] | None = None,
) -> dict[str, float]:
    """Return a price plus requested Greeks from a single differentiated pricer evaluation."""

    requested = list(_DEFAULT_GREEKS if greeks is None else greeks)
    tensor_params = _coerce_params(params, requires_grad=True)
    price = paths_fn(tensor_params)
    if price.ndim != 0:
        raise ValueError("paths_fn must return a scalar torch.Tensor price")
    if not requested:
        return {"price": float(price.detach().item())}

    need_second_order = "gamma" in [greek.lower() for greek in requested]
    needed_keys = []
    for greek in requested:
        key = _lookup_param_key(tensor_params, greek)
        if key not in needed_keys:
            needed_keys.append(key)
    first_order = torch.autograd.grad(
        price,
        [tensor_params[key] for key in needed_keys],
        allow_unused=True,
        create_graph=need_second_order,
    )
    grad_map = {
        key: torch.zeros_like(tensor_params[key]) if grad is None else grad
        for key, grad in zip(needed_keys, first_order)
    }

    results: dict[str, float] = {"price": float(price.detach().item())}
    for greek in requested:
        key = _lookup_param_key(tensor_params, greek)
        if greek.lower() == "gamma":
            second = torch.autograd.grad(grad_map[key], tensor_params[key], allow_unused=True)[0]
            value = torch.zeros_like(tensor_params[key]) if second is None else second
            results[greek] = float(value.detach().item())
        else:
            results[greek] = float(grad_map[key].detach().item())
    return results


def _price_from_floats(paths_fn: Callable[[TensorParams], torch.Tensor], params: Mapping[str, float]) -> float:
    tensor_params = _coerce_params(params, requires_grad=False)
    return float(paths_fn(tensor_params).detach().item())


def _finite_difference_value(
    paths_fn: Callable[[TensorParams], torch.Tensor],
    params: Mapping[str, float],
    key: str,
    bump: float,
) -> float:
    base = float(params[key])
    lower_two = dict(params)
    lower_one = dict(params)
    upper_one = dict(params)
    upper_two = dict(params)
    lower_two[key] = base - 2.0 * bump
    lower_one[key] = base - bump
    upper_one[key] = base + bump
    upper_two[key] = base + 2.0 * bump
    return (
        _price_from_floats(paths_fn, lower_two)
        - 8.0 * _price_from_floats(paths_fn, lower_one)
        + 8.0 * _price_from_floats(paths_fn, upper_one)
        - _price_from_floats(paths_fn, upper_two)
    ) / (12.0 * bump)


def compare_aad_vs_finite_diff(
    paths_fn: Callable[[TensorParams], torch.Tensor],
    params: dict[str, float],
    bump: float = 1e-4,
) -> pd.DataFrame:
    """Return side-by-side AAD and finite-difference estimates."""

    if bump <= 0.0:
        raise ValueError(f"bump must be positive, received {bump}")
    requested = [greek for greek in _DEFAULT_GREEKS if any(alias in params for alias in _GREEK_TO_PARAM[greek])]
    aad = aad_price_and_greeks(paths_fn, params, greeks=requested)

    rows: list[dict[str, float | str]] = []
    for greek in requested:
        key = _lookup_param_key(params, greek)
        fd_value = _finite_difference_value(paths_fn, params, key, bump)
        aad_value = aad[greek]
        abs_diff = abs(aad_value - fd_value)
        rel_diff = abs_diff / max(abs(fd_value), 1e-12)
        rows.append(
            {
                "greek": greek,
                "aad_value": float(aad_value),
                "fd_value": float(fd_value),
                "abs_diff": float(abs_diff),
                "rel_diff": float(rel_diff),
            }
        )
    return pd.DataFrame.from_records(rows, columns=["greek", "aad_value", "fd_value", "abs_diff", "rel_diff"])


__all__ = [
    "aad_price_and_greeks",
    "build_differentiable_gbm_pricer",
    "compare_aad_vs_finite_diff",
]
