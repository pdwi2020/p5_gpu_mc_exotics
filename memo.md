# P5 Memo — Dual-Target Full-Matrix GPU Monte Carlo for Exotics

## Objective

P5 benchmarks a full pricing matrix for path-dependent options under three stochastic models and three Monte Carlo methods, with a dual-target runtime surface: local CPU plus Apple MPS, and a separate remote CPU plus CUDA workflow. The goal is not only to show that the numerical methods work, but to put them behind a reproducible benchmark/report pipeline that can survive scrutiny in an interview or code review.

The implemented v1 scope is:

- Models: GBM, Heston, Bates
- Payoffs: European call, European put, barrier up-out call, barrier down-in put, Asian arithmetic call, Asian geometric call, lookback fixed call
- Methods: standard MC, QMC, MLMC
- Local backends: CPU and MPS
- Remote backends: CPU and CUDA through a separate artifact workflow

The repo intentionally does not include American options, LSMC, Greeks, PDE solvers, or market calibration in v1.

## Numerical Design

The model layer preserves the original numerical choices where they were already correct:

- GBM uses exact lognormal discretization.
- Heston uses full-truncation Euler for variance.
- Bates extends Heston with Merton-style compound-Poisson log jumps.

The payoff layer remains fully vectorized and covers all seven supported products. The architectural change in this implementation is that pricing is now routed through one shared `pricing.py` surface that dispatches the same model/product definitions across CPU NumPy and torch-based MPS/CUDA paths.

Standard MC uses antithetic variates everywhere. For non-European payoffs, the implementation adds a European-call control variate. Under GBM the control price is Black-Scholes. Under Heston and Bates the control anchor is estimated on an independent pilot sample so the control remains model-consistent without pretending to have a closed form that the repo does not actually implement.

QMC uses Sobol sequences on both CPU and GPU paths. CPU QMC is driven by `scipy.stats.qmc.Sobol`; GPU QMC uses `torch.quasirandom.SobolEngine`. Brownian bridge is enabled by default and applied independently to each Brownian factor before the factors are consumed by the model simulation. For Bates, extra Sobol dimensions are reserved for jump-count and jump-size randomness so the jump leg is covered by the QMC driver rather than left to pseudorandom fallback.

MLMC keeps the Giles structure: coupled fine/coarse paths, empirical `alpha`, `beta`, `gamma` estimation, and level-wise allocations derived from the same optimal allocation formula across backends. The public benchmark maps path budgets into MLMC tolerances so MLMC can live on the same benchmark surface as standard MC and QMC.

## Benchmark Surface And Results

The repo now exposes explicit run modes instead of one monolithic benchmark entrypoint:

- `make smoke`
- `make run`
- `make cuda-benchmark`
- `make merge-cuda`

The canonical local run is [results/full_local_matrix](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/results/full_local_matrix). On April 10, 2026, `make run` completed successfully on the current machine and produced:

- `252` local benchmark rows
- `36` convergence rows
- `24` passing tests with `73%` coverage

Key outputs are:

- [local/benchmark.csv](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/results/full_local_matrix/local/benchmark.csv)
- [benchmark_merged.csv](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/results/full_local_matrix/benchmark_merged.csv)
- [convergence.csv](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/results/full_local_matrix/convergence.csv)
- [price_accuracy_table.csv](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/results/full_local_matrix/price_accuracy_table.csv)
- [speedup_summary.json](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/results/full_local_matrix/speedup_summary.json)
- [summary.json](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/results/full_local_matrix/summary.json)

The local performance result is mixed rather than flattering:

- local MPS vs CPU mean speedup: `1.1049x`
- local MPS vs CPU median speedup: `0.3139x`

That combination means MPS helps some rows enough to lift the mean above `1x`, but the median row is still slower on MPS. This is plausible for a matrix that mixes cheap kernels, small path counts, path-dependent payoffs, and MLMC overhead. The right conclusion is not “GPU acceleration failed.” The right conclusion is that MPS integration is complete, but the current workload mix does not support a blanket claim that local MPS is faster than CPU across the board.

The local pricing accuracy table uses the largest local CPU standard-MC row in each model/payoff family as the reference surface. On the current local run:

- median absolute error: `0.189669`
- max absolute error: `1.630717`

These are benchmark-level consistency numbers, not analytical error bounds.

## Convergence Behavior

MLMC convergence diagnostics are generated for three representative products across all three models:

- European call
- Asian geometric call
- Barrier up-out call

The resulting tables and plots live in:

- [convergence.csv](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/results/full_local_matrix/convergence.csv)
- [/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/results/full_local_matrix/convergence_plots](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/results/full_local_matrix/convergence_plots)

The implemented convergence pipeline uses the same CPU MLMC structure that the earlier prototype already had, but it is now integrated into the public artifact pipeline. The repo therefore produces actual `alpha`, `beta`, `gamma` estimates per model/payoff study rather than leaving convergence as notebook-only or placeholder commentary.

## CUDA Workflow

The CUDA surface is implemented as a separate workflow because the current machine exposes MPS but not CUDA. The repo behavior is explicit:

- `make cuda-benchmark` aborts immediately with a clear runtime error if CUDA is unavailable.
- `make merge-cuda` expects a schema-compatible `results/<run_name>/cuda/benchmark.csv` bundle and merges it mechanically with the local artifacts.

This path was verified locally only as a schema/merge workflow, not as a real CUDA benchmark. That limitation is real and documented. The project should only claim real CUDA results after running `make cuda-benchmark` on a CUDA host.

## What Improved Relative To The Prototype

The main improvements are infrastructural as much as numerical:

- shared-drive environment contract instead of repo-local `.venv`
- typed config instead of flat/manual YAML parsing
- explicit smoke/run/cuda/merge commands
- full local model × payoff × method matrix instead of a thin GBM-only public benchmark
- deterministic artifact set under `results/<run_name>/`
- populated AlphaEngine trace artifacts:
  - [blueprint.json](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/docs/alpha_engine_trace/blueprint.json)
  - [ambiguity_log.md](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/docs/alpha_engine_trace/ambiguity_log.md)

## Limitations

Several limits remain and they should stay explicit:

- CUDA was not available on the current machine, so there are no real CUDA benchmark numbers in this repo state.
- MPS requires device-native precision handling; the implementation uses `float32` on MPS and `float64` on CPU/CUDA to avoid unsupported dtype failures.
- The MLMC public budget mapping uses epsilon scaling from the configured path budgets. That makes the benchmark surface coherent, but it is still a benchmark convention rather than a market-facing tolerance choice.
- The local benchmark is designed to finish in a practical time. That means the default path counts are moderate rather than maximal.

## Bottom Line

P5 is now a functioning research repo rather than a promising prototype. The full local matrix runs, the test suite is above the required coverage threshold, the docs match the measured state, and the remote CUDA workflow is implemented with an honest boundary: wired, tested for schema/merge behavior, but not falsely claimed as executed on this machine.
