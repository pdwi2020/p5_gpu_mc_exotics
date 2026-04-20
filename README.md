# P5 — GPU-Accelerated Monte Carlo for Exotic Options (Heston, Bates, HHW)

[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/) [![Tests](https://img.shields.io/badge/tests-75%20passing-brightgreen.svg)]() [![CUDA](https://img.shields.io/badge/CUDA-T4%20%7C%20L4-76B900.svg)]() [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> Full-matrix Monte Carlo benchmark for exotic option pricing across **GBM, Heston, Bates, and Heston-Hull-White** dynamics, with standard MC + Sobol QMC + MLMC, plus Malliavin integration-by-parts Greeks (Fournie et al. 1999) for path-dependent payoffs and an Nsight Compute runbook.

## TL;DR (Tesla T4 vs CPU, samples-per-second speedups)

| Model | T4 speedup over CPU |
| --- | ---: |
| Heston | **12x** |
| HHW | **8x** |
| Bates | **6x** |
| GBM | **3x** |

Honest negative: Sobol QMC on Bates jump-payoffs improves only ~1.2x over pseudo-random on the T4 benchmark. Indicator discontinuities blunt the smooth-QMC variance reduction you would hope to get on jump-triggered or knock-out-style structure.

## Background

GPU Monte Carlo for stochastic-volatility option pricing is a standard quant use case that becomes interesting in three places: (a) the per-step kernel design under register pressure, (b) variance reduction and Greek estimation, and (c) honest profiling instead of one-off headline speedups. This repo does all three on Colab-class NVIDIA hardware, with the benchmark artifacts checked into the repo.

Models implemented:

- **GBM** (baseline)
- **Heston (1993)** stochastic volatility
- **Bates (1996)** Heston + Merton jumps
- **Heston-Hull-White** stochastic rates added to Heston

Methods: standard MC, **Sobol QMC**, **Multi-Level Monte Carlo** (MLMC, Giles 2008). Greeks: **Malliavin integration-by-parts** (Fournie et al. 1999) for Asian, lookback, and barrier payoffs, plus an AAD layer for independent gradient checks.

## What's in the repo

- `src/p5/gpu_kernels.py` — CUDA kernels for `gpu_simulate_bates`, `gpu_simulate_hhw`, `gpu_simulate_gbm`
- `src/p5/models.py`, `src/p5/bates.py`, `src/p5/hhw.py` — GBM/Heston/Bates/HHW dynamics and reference pricing surfaces
- `src/p5/mc_mlmc.py` — Multi-Level Monte Carlo estimator and coupled fine/coarse corrections
- `src/p5/qmc_convergence_study.py` — Sobol vs pseudo-random convergence study
- `src/p5/malliavin_path.py` — integration-by-parts Greeks for Asian / lookback / barrier
- `src/p5/aad.py` — automatic adjoint differentiation layer with finite-difference cross-checks
- `src/p5/extended_benchmark_grid.py` — full Model x Payoff x Method x Backend grid
- `scripts/profile_kernel.py` — wrapped entry point for `ncu` profiling
- `scripts/run_l4_benchmark.py` — Colab benchmark driver for the T4/L4 workflow
- `docs/nsight_runbook.md` — Nsight Compute runbook (what to read, what "good" looks like)
- `configs/p5_config.yaml` — typed config (`seed: 42`, `n_paths`, `n_steps`, etc.)
- `tests/` — 75 passing
- `memo.md` — research memo

## Supported matrix

- **Models**: `gbm`, `heston`, `bates`, `hhw` (`heston-hull-white`)
- **Payoffs**: `european_call`, `european_put`, `barrier_up_out_call`, `barrier_down_in_put`, `asian_arithmetic_call`, `asian_geometric_call`, `lookback_fixed_call`
- **Methods**: `standard_mc`, `qmc` (Sobol), `mlmc` (Giles)
- **Local backends**: `cpu`, `mps`
- **Remote backends**: `cpu`, `cuda`

## How to reproduce

```bash
git clone https://github.com/pdwi2020/p5_gpu_mc_exotics.git
cd p5_gpu_mc_exotics
python3.14 -m venv .venv && source .venv/bin/activate
pip install -e .[dev]
make backtest    # alias of make run; runs the default local benchmark grid
make test        # 75 tests
```

The default local config in `configs/p5_config.yaml` runs the production benchmark surface for `gbm`, `heston`, and `bates`. The four-model extended benchmark, including HHW and the published T4 speedups above, is driven by `scripts/run_l4_benchmark.py`.

To rerun the Colab T4 benchmark with the bundled driver, see `scripts/run_l4_benchmark.py` (the script name is historical; it works on T4 too) and the Nsight Compute profiling instructions in `docs/nsight_runbook.md`.

## Methodology highlights

- **Carr-Madan FFT** reference pricing as the cross-check for Heston, Bates, and HHW European-call cases
- **Multi-Level Monte Carlo** for variance-vs-cost optimal level allocation (Giles 2008)
- **Sobol QMC** with scrambling for low-discrepancy convergence on smoother payoffs
- **Malliavin integration-by-parts Greeks** (Fournie, Lasry, Lebuchoux, Lions, Touzi 1999) for path-dependent payoffs where finite-difference Greeks are noisy
- **AAD layer** as an independent gradient estimator; finite-difference agreement is tested to about `1e-3` on validated Greeks
- **Nsight Compute** runbook in `docs/nsight_runbook.md`: what metrics to read (`sm__warps_active.avg.pct_of_peak_sustained_active`, `launch__registers_per_thread`, `dram__bytes.sum.per_second`) and how to interpret them

## Honest caveats

- **Sobol jump-payoff QMC underperforms**: on the T4 benchmark, Sobol for Bates improves only ~1.2x over pseudo-random because indicator discontinuities destroy much of the smoothness QMC needs.
- **Lookback Sobol best, barrier Sobol worst**: the checked-in convergence study reports a median `3.78x` variance-reduction speedup at the largest grid size, with lookback around `8x` best and barrier roughly `0.7-1x`.
- **L4 quota exhausted, T4 is the production benchmark**: the original benchmark plan targeted Colab L4, but the checked-in published run is the Tesla T4 artifact under `results/colab_t4_run/`.
- **Nsight profile rerun is documented but not executed in this snapshot**: `docs/nsight_runbook.md` lists the exact `ncu` commands and the reading order, but the actual `.ncu-rep` capture remains a user step on NVIDIA hardware.

## References

- Heston, S. L. (1993). A closed-form solution for options with stochastic volatility. *Review of Financial Studies* 6(2).
- Bates, D. S. (1996). Jumps and stochastic volatility: exchange rate processes implicit in Deutschemark options. *Review of Financial Studies* 9(1).
- Carr, P. & Madan, D. (1999). Option valuation using the fast Fourier transform. *Journal of Computational Finance* 2(4).
- Fournie, E., Lasry, J.-M., Lebuchoux, J., Lions, P.-L. & Touzi, N. (1999). Applications of Malliavin calculus to Monte Carlo methods in finance. *Finance and Stochastics* 3(4).
- Giles, M. B. (2008). Multilevel Monte Carlo path simulation. *Operations Research* 56(3).
- Sobol, I. M. (1967). Distribution of points in a cube and the approximate evaluation of integrals.

## Project context

This repo is project **P5 (flagship)** in a 5-project quant research portfolio prepared for buy-side QR internship applications (Summer 2027). The other 4:

- [`p1_factor_research`](https://github.com/pdwi2020/p1_factor_research) — Cross-sectional equity factor research on Russell-3000 with BARRA + Almgren-Chriss capacity
- [`p2_market_maker`](https://github.com/pdwi2020/p2_market_maker) — Avellaneda-Stoikov HFT market maker with HJB derivation and queue-reactive Glosten-Milgrom layer (also flagship)
- [`p3_vol_surface`](https://github.com/pdwi2020/p3_vol_surface) — Volatility surface dynamics: SVI + SSVI + rBergomi calibration, HAR-RV vs GARCH(1,1) horserace
- [`p4_stat_arb`](https://github.com/pdwi2020/p4_stat_arb) — S&P 500 statistical arbitrage with Bonferroni + BH + BY + Storey + Hansen SPA + White Reality Check

## License

MIT. See `LICENSE`.
