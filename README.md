# P5 — GPU-Accelerated Monte Carlo for Exotic Options (Heston, Bates, HHW)

[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/) [![Tests](https://img.shields.io/badge/tests-75%20passing-brightgreen.svg)]() [![CUDA](https://img.shields.io/badge/CUDA-T4%20%7C%20L4-76B900.svg)]() [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> Full-matrix Monte Carlo benchmark for exotic option pricing across GBM, Heston, Bates, and Heston-Hull-White dynamics, with standard MC, Sobol QMC, MLMC, Malliavin integration-by-parts Greeks, and published benchmark artifacts checked into the repo.

## TL;DR (Tesla T4 vs CPU, samples-per-second speedups)

| Model | T4 speedup over CPU |
| --- | ---: |
| Heston | **12x** |
| HHW | **8x** |
| Bates | **6x** |
| GBM | **3x** |

The production CUDA artifact is the Tesla T4 benchmark under `results/full_local_matrix/` and `results/colab_t4_run/`. The headline is simple: the more realistic the dynamics, the more the GPU earns its keep, but the variance-reduction story is payoff-dependent and not uniformly flattering.

![T4 CUDA speedup vs CPU](results/full_local_matrix/cuda_speedup.png)

## Background

Exotic option pricing is a natural GPU problem because the workload is embarrassingly parallel at the path level, but realistic implementations get harder once the model stops being plain GBM. Stochastic volatility adds extra state variables, jumps introduce path discontinuities, stochastic rates increase dimensionality again, and path-dependent payoffs turn a cheap terminal-value payoff into a reduction over the whole trajectory.

That is why this repo is not just a one-off speedup screenshot. It is a full benchmark surface covering local CPU and MPS runs, remote CUDA runs on Colab-class hardware, convergence studies, variance-reduction experiments, and Greek estimation techniques that stay usable when bump-and-revalue becomes too noisy.

The repo focuses on the use case that matters in practice: pricing and benchmarking a realistic basket of payoffs across a realistic ladder of models, then being honest about where Monte Carlo variance reduction works well and where discontinuities push back.

## Models & methods

- **Models**: GBM baseline, Heston stochastic volatility, Bates stochastic volatility with jumps, and Heston-Hull-White stochastic rates.
- **Payoffs**: European vanilla, Asian geometric, barriers, and the broader payoff surface listed in the supported matrix below.
- **Monte Carlo engines**: standard pseudo-random MC, Sobol quasi-Monte Carlo with scrambling, and Multi-Level Monte Carlo.
- **Greeks**: Malliavin integration-by-parts estimators for path-dependent payoffs, plus an AAD layer for independent gradient checks.
- **Backends**: local `cpu` and `mps`, plus remote `cuda` on Tesla T4 / L4-class hardware.
- **Benchmarking philosophy**: compare throughput, convergence shape, and methodological failure modes rather than publishing a single cherry-picked speedup.

## Headline figures

### GPU speedup

The local matrix shows the Apple-silicon story, while the CUDA matrix shows the production benchmark story. The important qualitative result is that the gap widens as the state dynamics and per-path control flow get more complex.

![Local speedup CPU vs MPS](results/full_local_matrix/local_speedup.png)
![Tesla T4 CUDA speedup vs CPU](results/full_local_matrix/cuda_speedup.png)

### Convergence: Monte Carlo error vs n_paths (GBM baseline)

GBM is the baseline sanity check. The payoff families already show the core lesson for the rest of the repo: smooth functionals converge cleanly, while barrier structure is noisier because hitting events make the estimator more discontinuous.

![GBM European call MC convergence](results/full_local_matrix/convergence_plots/gbm_european_call.png)
![GBM Asian geometric call MC convergence](results/full_local_matrix/convergence_plots/gbm_asian_geometric_call.png)
![GBM barrier up-out call MC convergence](results/full_local_matrix/convergence_plots/gbm_barrier_up_out_call.png)

### Heston stochastic volatility

Heston is where the benchmark becomes interesting. The variance process makes each path materially richer than GBM, and the GPU speedup starts to look more like a real systems result than a toy benchmark.

![Heston European call convergence](results/full_local_matrix/convergence_plots/heston_european_call.png)
![Heston Asian geometric call convergence](results/full_local_matrix/convergence_plots/heston_asian_geometric_call.png)
![Heston barrier up-out call convergence](results/full_local_matrix/convergence_plots/heston_barrier_up_out_call.png)

### Bates (Heston + Merton jumps)

Bates is the stress test for both implementation and variance reduction. Jumps raise per-path complexity, but they also make some of the smoother convergence narratives less reliable, especially once barriers and knock-out logic enter the picture.

![Bates European call convergence](results/full_local_matrix/convergence_plots/bates_european_call.png)
![Bates Asian geometric call convergence](results/full_local_matrix/convergence_plots/bates_asian_geometric_call.png)
![Bates barrier up-out call convergence](results/full_local_matrix/convergence_plots/bates_barrier_up_out_call.png)

### Smoke-scale local validation matrix

The smoke matrix is the same convergence surface at smaller local scales. It is useful because it shows the same broad ordering before paying the full runtime bill of the larger local matrix. In other words, the smoke run is not the published benchmark, but it is a credible development-time checkpoint.

#### GBM smoke matrix

![GBM European call smoke convergence](results/smoke_local_matrix/convergence_plots/gbm_european_call.png)
![GBM Asian geometric call smoke convergence](results/smoke_local_matrix/convergence_plots/gbm_asian_geometric_call.png)
![GBM barrier up-out call smoke convergence](results/smoke_local_matrix/convergence_plots/gbm_barrier_up_out_call.png)

#### Heston smoke matrix

![Heston European call smoke convergence](results/smoke_local_matrix/convergence_plots/heston_european_call.png)
![Heston Asian geometric call smoke convergence](results/smoke_local_matrix/convergence_plots/heston_asian_geometric_call.png)
![Heston barrier up-out call smoke convergence](results/smoke_local_matrix/convergence_plots/heston_barrier_up_out_call.png)

#### Bates smoke matrix

![Bates European call smoke convergence](results/smoke_local_matrix/convergence_plots/bates_european_call.png)
![Bates Asian geometric call smoke convergence](results/smoke_local_matrix/convergence_plots/bates_asian_geometric_call.png)
![Bates barrier up-out call smoke convergence](results/smoke_local_matrix/convergence_plots/bates_barrier_up_out_call.png)

### Sobol QMC convergence study

The Sobol study is included separately because convergence behavior is not monotone across payoff families. Smooth payoffs can benefit strongly, while discontinuous barrier or jump-triggered payoffs can erase much of the low-discrepancy edge.

![Sobol vs pseudo-random convergence](results/qmc_convergence/qmc_convergence.png)

Notice how smooth payoffs benefit more than discontinuous ones. Asian-style structure tends to cooperate with QMC, while barrier logic and Bates jump effects introduce the indicator-discontinuity headwinds that show up directly in the checked-in results.

### Colab T4 production benchmark

The T4 figure is the artifact to treat as production. The L4 smoke run is still useful because it validates the workflow, but quota and availability constraints mean the T4 run is the publishable reference benchmark in this snapshot.

![T4 production benchmark convergence](results/colab_t4_run/extended_benchmark_convergence.png)
![L4 smoke benchmark](results/l4_smoke/extended_benchmark_convergence.png)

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

The benchmark assets already checked into `results/` cover both development-scale local runs and Colab-class CUDA runs, which makes it possible to inspect convergence and speedup behavior without rerunning the full stack immediately.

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

To rerun the Colab T4 benchmark with the bundled driver, see `scripts/run_l4_benchmark.py`. The script name is historical and still works for T4. For profiling, follow the exact Nsight Compute instructions in `docs/nsight_runbook.md`.

If you only want a fast local sanity pass before committing to the larger grid, the `results/smoke_local_matrix/` artifact shows the kind of smaller-scale surface the repo uses during development and iteration.

## Methodology highlights

- **Carr-Madan FFT reference pricing** is used as the cross-check for Heston, Bates, and HHW European-call cases so the Monte Carlo stack is not grading its own homework.
- **Multi-Level Monte Carlo** is present for cost-aware variance reduction rather than only raw variance reduction. The relevant question is error per unit compute, not just error at a fixed path count.
- **Sobol QMC with scrambling** is used because low-discrepancy gains are highly sensitive to payoff smoothness. The repo explicitly measures where Sobol helps and where it does not.
- **Malliavin integration-by-parts Greeks** matter for path-dependent payoffs where finite-difference estimators become noisy or computationally expensive. This is a substantive modeling feature, not README decoration.
- **AAD cross-checks** give an independent gradient path and help keep the Malliavin estimators honest. The tests target agreement on validated Greeks to about `1e-3`.
- **Kernel profiling discipline** is documented in `docs/nsight_runbook.md`, including the reading order for occupancy, register pressure, and memory-throughput metrics.

More concretely, the workflow in this repo treats pricing accuracy, gradient accuracy, and hardware efficiency as linked concerns:

1. Start from reference pricing where possible.
2. Check convergence shape across payoffs, not just end-of-run prices.
3. Measure variance reduction on the payoffs that practitioners actually care about.
4. Profile the GPU kernels so speedup claims have a hardware narrative behind them.

That combination is what makes the benchmark surface more credible than a single timing table. The checked-in images let a reviewer inspect whether the error curves, the speedup curves, and the modeling story are consistent with one another.

## Honest caveats

- **Sobol jump-payoff QMC underperforms**: on the T4 benchmark, Sobol for Bates improves only about `1.2x` over pseudo-random because indicator discontinuities destroy much of the smoothness QMC needs.
- **Lookback and Asian structure are friendlier than barriers**: the checked-in convergence study reports materially better QMC behavior on smoother path functionals than on knock-out style payoffs.
- **L4 quota was not the final publication path**: the original benchmark plan targeted Colab L4, but the checked-in production artifact is the Tesla T4 run under `results/colab_t4_run/`.
- **HHW is in the implementation and benchmark matrix even though the README figures focus on the richest artifact families already exported to PNG**: the absence of an HHW plot here is an artifact-packaging choice, not a missing model.
- **Nsight capture is documented, not bundled**: `docs/nsight_runbook.md` contains the exact `ncu` commands and interpretation workflow, but the `.ncu-rep` capture remains a rerunnable user step on NVIDIA hardware.

The short version is that this project is intentionally stronger on methodological honesty than on polished benchmark marketing. Where a technique falls short, the README says so and the figures show it.

## Project structure (tree)

```text
.
├── src/
│   └── p5/
│       ├── aad.py
│       ├── bates.py
│       ├── benchmark.py
│       ├── config.py
│       ├── convergence.py
│       ├── extended_benchmark_grid.py
│       ├── gpu_kernels.py
│       ├── greeks.py
│       ├── hhw.py
│       ├── lsmc.py
│       ├── malliavin_path.py
│       ├── mc_mlmc.py
│       ├── mc_qmc.py
│       ├── mc_standard.py
│       ├── models.py
│       ├── payoffs.py
│       ├── pricing.py
│       └── qmc_convergence_study.py
├── scripts/
│   ├── profile_kernel.py
│   └── run_l4_benchmark.py
├── tests/
│   ├── test_aad.py
│   ├── test_bates.py
│   ├── test_convergence.py
│   ├── test_extended_benchmark_grid.py
│   ├── test_greeks.py
│   ├── test_hhw.py
│   ├── test_lsmc.py
│   ├── test_malliavin_path.py
│   ├── test_mlmc.py
│   ├── test_models.py
│   ├── test_payoffs.py
│   ├── test_qmc_convergence_study.py
│   ├── test_qmc_standard_gpu.py
│   └── test_run_l4_benchmark.py
└── results/
    ├── colab_t4_run/
    ├── full_local_matrix/
    │   └── convergence_plots/
    ├── l4_smoke/
    ├── qmc_convergence/
    └── smoke_local_matrix/
        └── convergence_plots/
```

## References

- Heston, S. L. (1993). A closed-form solution for options with stochastic volatility. *Review of Financial Studies* 6(2).
- Bates, D. S. (1996). Jumps and stochastic volatility: exchange rate processes implicit in Deutschemark options. *Review of Financial Studies* 9(1).
- Carr, P. & Madan, D. (1999). Option valuation using the fast Fourier transform. *Journal of Computational Finance* 2(4).
- Fournie, E., Lasry, J.-M., Lebuchoux, J., Lions, P.-L. & Touzi, N. (1999). Applications of Malliavin calculus to Monte Carlo methods in finance. *Finance and Stochastics* 3(4).
- Giles, M. B. (2008). Multilevel Monte Carlo path simulation. *Operations Research* 56(3).
- Sobol, I. M. (1967). Distribution of points in a cube and the approximate evaluation of integrals.

## Project context (sister repos)

This repo is project **P5 (flagship)** in a 5-project quant research portfolio prepared for buy-side QR internship applications (Summer 2027). The other 4:

- [`p1_factor_research`](https://github.com/pdwi2020/p1_factor_research) — Cross-sectional equity factor research on Russell-3000 with BARRA + Almgren-Chriss capacity
- [`p2_market_maker`](https://github.com/pdwi2020/p2_market_maker) — Avellaneda-Stoikov HFT market maker with HJB derivation and queue-reactive Glosten-Milgrom layer (also flagship)
- [`p3_vol_surface`](https://github.com/pdwi2020/p3_vol_surface) — Volatility surface dynamics: SVI + SSVI + rBergomi calibration, HAR-RV vs GARCH(1,1) horserace
- [`p4_stat_arb`](https://github.com/pdwi2020/p4_stat_arb) — S&P 500 statistical arbitrage with Bonferroni + BH + BY + Storey + Hansen SPA + White Reality Check

Taken together, the portfolio is meant to show breadth across asset pricing, market microstructure, volatility modeling, and statistical arbitrage. `p5_gpu_mc_exotics` is the numerical methods and systems benchmark entry in that stack.

## License

MIT. See `LICENSE`.
