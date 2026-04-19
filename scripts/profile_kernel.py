from __future__ import annotations

import argparse
import time

import torch

from p5.bates import BatesParams
from p5.gpu_kernels import get_device, gpu_simulate_bates, gpu_simulate_gbm, gpu_simulate_hhw
from p5.hhw import HHWParams, flat_theta_r_curve


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _bates_params(model: str) -> BatesParams:
    jumps = {"lambda_j": 0.0, "mu_j": 0.0, "sigma_j": 0.0} if model == "heston" else {"lambda_j": 0.5, "mu_j": -0.08, "sigma_j": 0.2}
    return BatesParams(100.0, 0.03, 0.0, 2.0, 0.04, 0.35, -0.6, 0.04, jumps["lambda_j"], jumps["mu_j"], jumps["sigma_j"])


def _hhw_params() -> HHWParams:
    a, rate = 0.7, 0.03
    return HHWParams(100.0, 0.01, 1.8, 0.04, 0.25, -0.55, 0.04, a, 0.015, 0.25, -0.15, flat_theta_r_curve(rate, a))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["gbm", "heston", "bates", "hhw"], required=True)
    parser.add_argument("--n-paths", type=int, required=True)
    parser.add_argument("--n-steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    device = get_device("auto")
    _sync(device)
    start = time.perf_counter()
    if args.model == "gbm":
        gpu_simulate_gbm(100.0, 0.05, 0.2, 1.0, args.n_steps, args.n_paths, device, seed=args.seed)
    elif args.model in {"heston", "bates"}:
        gpu_simulate_bates(_bates_params(args.model), 1.0, args.n_steps, args.n_paths, device, seed=args.seed, antithetic=True)
    else:
        gpu_simulate_hhw(_hhw_params(), 1.0, args.n_steps, args.n_paths, device, seed=args.seed, antithetic=True)
    _sync(device)
    print(f"KERNEL_DONE elapsed={time.perf_counter() - start:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
