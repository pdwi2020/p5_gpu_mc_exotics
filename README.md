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

Verified through Week 6 (April 19, 2026) in the shared drive environment at `/Volumes/Crucial X9/alpha_engine/.venv`:

- `make install` succeeded
- `make smoke`, `make run`, `make test` all succeeded; `make test` reports `75 passed`
- `make cuda-benchmark` exits cleanly with the expected `CUDA not available` message on this host
- `make merge-cuda` integrates a remote CUDA artifact bundle into the local run directory

**Week 4** added Bates (Heston + Merton jumps) and Heston-Hull-White CUDA kernels with Carr-Madan reference pricing. **Week 5** added Malliavin integration-by-parts Greeks (Asian/lookback/barrier per Fournié 1999) and a Sobol QMC variance-reduction study (median 3.78x reduction at n=16384; lookback 8x best, barrier 0.7-1x). **Week 6** ran an extended benchmark grid on Tesla T4 (L4 quota was exhausted) — 256 rows under `results/colab_t4_run/`.

T4 vs CPU samples/sec speedups:

| Model | CUDA / CPU samples-per-sec speedup |
| --- | ---: |
| Heston | **12x** |
| HHW | **8x** |
| Bates | 6x |
| GBM | 3x |

Honest negative: Sobol jump-payoffs (Bates) only 1.2x on T4 — the indicator discontinuity at jump arrivals blunts QMC variance reduction. This is a real finding documented in the memo (`memo.md`), not a bug.

The nsight-compute kernel profile (Week 6 deliverable, runbook at `docs/nsight_runbook.md`) is staged but not yet executed on a live CUDA runtime; it can be re-run on the next Colab GPU session.

## Reproducibility

- Python: `3.14.3` (shared env at `/Volumes/Crucial X9/alpha_engine/.venv`)
- Seed: `seed: 42` in `configs/p5_config.yaml`, `configs/p5_smoke.yaml`, `configs/p5_cuda.yaml`
- Data: synthetic; no external data dependency
- Hardware: CPU/MPS local; remote CUDA via Colab T4 (free tier) or L4 (premium credits) — replay via `colab-exec --accelerator T4 --timeout 1500 -f scripts/run_l4_benchmark.py`
- Entry points: `make run` (full local matrix), `make backtest` (alias of run), `make smoke` (reduced), `make cuda-benchmark` (CUDA only), `make merge-cuda` (merge remote bundle), `make test`
- Tests: `make test` — 75 passing, 73% coverage on `src/p5`
- T4 results bundle: `results/colab_t4_run/` (extended_benchmark_grid.csv, summary.json, extended_benchmark_convergence.png)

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
