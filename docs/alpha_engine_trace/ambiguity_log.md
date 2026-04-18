# P5 Ambiguity Log

- Heston uses full-truncation Euler on both CPU and torch backends.
- Bates jump increments are modeled as compound-Poisson log jumps; QMC maps Sobol uniforms into Poisson counts plus Gaussian jump sizes.
- Multi-factor Sobol construction applies Brownian bridge independently to each Brownian factor, then combines factors inside the Heston/Bates simulator.
- GPU support is required for standard MC, QMC, and MLMC in v1 so the benchmark matrix stays comparable across methods instead of treating GPU as a one-off accelerator.
- Dual-target benchmarking is split into local MPS and remote CUDA workflows because the current machine exposes MPS but not CUDA, while the artifact schema is shared for mechanical merging.
- MLMC uses epsilon scaling from the configured path budgets so the public benchmark matrix can compare all three methods under one budget surface.