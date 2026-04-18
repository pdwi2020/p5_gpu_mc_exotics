# P5 — Dual-Target GPU Monte Carlo for Exotics

P5 is a full-matrix Monte Carlo benchmark repo for exotic option pricing across GBM, Heston, and Bates dynamics. The project now runs from the shared drive environment, supports standard MC, QMC, and MLMC on CPU plus local MPS, and exposes a separate remote CUDA workflow with schema-compatible merge artifacts.

## Shared Environment

Use the shared drive interpreter:

```bash
/Volumes/Crucial X9/alpha_engine/.venv/bin/python
```

Install the project into that env:

```bash
make install
```

## Supported Matrix

- Models: `gbm`, `heston`, `bates`
- Payoffs: `european_call`, `european_put`, `barrier_up_out_call`, `barrier_down_in_put`, `asian_arithmetic_call`, `asian_geometric_call`, `lookback_fixed_call`
- Methods: `standard_mc`, `qmc`, `mlmc`
- Local backends: `cpu`, `mps`
- Remote backends: `cpu`, `cuda`

QMC uses Sobol sequences on CPU and torch Sobol on GPU paths, with Brownian bridge enabled by default. MLMC uses Giles-style coupled fine/coarse corrections with empirical `alpha`, `beta`, `gamma` estimation.

## Commands

```bash
make install
make smoke
make run
make cuda-benchmark
make merge-cuda
make test
```

Behavior:

- `make smoke` runs a reduced CPU+MPS matrix and writes smoke artifacts under `results/smoke_local_matrix/`.
- `make run` runs the default local CPU+MPS matrix and writes the canonical artifact set under `results/full_local_matrix/`.
- `make cuda-benchmark` requires a CUDA host. On this machine it fails fast with a clear `CUDA benchmark requested but CUDA is not available in this environment` error.
- `make merge-cuda` merges a schema-compatible remote CUDA bundle into the local run directory.

## Verified State

Verified on April 10, 2026:

- `make install` succeeded in `/Volumes/Crucial X9/alpha_engine/.venv`
- `make smoke` succeeded
- `make run` succeeded
- `make test` succeeded with `24 passed` and `73%` coverage

The current canonical local run is:

- Summary: [summary.json](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/results/full_local_matrix/summary.json)
- Local benchmark table: [benchmark.csv](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/results/full_local_matrix/local/benchmark.csv)
- Merged benchmark view: [benchmark_merged.csv](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/results/full_local_matrix/benchmark_merged.csv)
- Convergence table: [convergence.csv](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/results/full_local_matrix/convergence.csv)
- Accuracy table: [price_accuracy_table.csv](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/results/full_local_matrix/price_accuracy_table.csv)
- Speedup summary: [speedup_summary.json](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/results/full_local_matrix/speedup_summary.json)

Measured local run facts:

- `252` benchmark rows across the full local matrix
- `36` convergence rows across the selected MLMC studies
- local MPS vs CPU mean speedup `1.1049x`
- local MPS vs CPU median speedup `0.3139x`
- median absolute pricing error `0.189669` against the local CPU standard-MC reference surface

The important result is not “MPS wins everywhere.” It doesn’t. MPS is functionally integrated across all three methods, but for this mixed matrix it is uneven and often slower on the median row. That is documented rather than hidden.

## Result Layout

`results/<run_name>/` contains:

- `local/benchmark.csv`
- `benchmark_merged.csv`
- `convergence.csv`
- `price_accuracy_table.csv`
- `speedup_summary.json`
- `summary.json`
- `convergence_plots/*.png`
- `local_speedup.png`
- `cuda_speedup.png` when CUDA artifacts are merged

## AlphaEngine Trace

The minimal trace artifacts are populated automatically:

- [blueprint.json](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/docs/alpha_engine_trace/blueprint.json)
- [ambiguity_log.md](/Volumes/Crucial X9/projects/p5_gpu_mc_exotics/docs/alpha_engine_trace/ambiguity_log.md)

## Limits

- CUDA was not available on this machine, so only the negative path for `make cuda-benchmark` was verified locally.
- Remote CUDA merge behavior is implemented and test-covered, but a real CUDA artifact bundle still needs to be generated on a CUDA host.
- The default local budget is intentionally moderate so `make run` finishes in a practical time while still covering the full model × payoff × method matrix.
