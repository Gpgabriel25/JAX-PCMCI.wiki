## Algorithms

### PCMCI (lagged causal discovery)
PCMCI combines a PC-style condition selection phase with a final MCI test phase.

- **PC phase**: for each target, iteratively removes candidate parents that are conditionally independent.
- **MCI phase**: tests remaining links using the parents of both source and target.

Key parameters (see [[Parameters]]):
- `tau_max`, `tau_min`: tested lag range (PCMCI defaults to lagged-only with `tau_min=1`).
- `pc_alpha`: significance for PC phase (use `None` to skip selection).
- `max_subsets`: cap on conditioning subsets tested per parent in the PC phase (samples when combinatorial).
- `alpha_level`: final significance for MCI tests.
- `fdr_method`: `None`, `fdr_bh`, or `bonferroni`.

Implementation notes:
- If the chosen test implements `run_batch`, PCMCI uses batch MCI by default to accelerate GPU/TPU execution.
- PCMCI and PCMCI+ precompute lagged data internally to avoid repeated construction.
- Batching in PC and MCI phases is memory-aware when `batch_size` is not explicitly set.

### PCMCI+ (lagged + contemporaneous)
PCMCI+ extends PCMCI to allow $\tau=0$ links and adds an orientation phase.

- **Skeleton discovery**: PC-stable including $\tau=0$ links.
- **Orientation**: time order and v-structure rules orient contemporaneous edges.
- **MCI testing**: final tests with full conditioning sets.

PCMCI+ defaults to `tau_min=0` and adds `orientation_alpha` for orientation tests.

### Where to look in code
- Algorithms: `jax_pcmci/algorithms/pcmci.py` and `jax_pcmci/algorithms/pcmci_plus.py`
- Results & plots: `jax_pcmci/results.py`
- Parallel helpers: `jax_pcmci/parallel.py`
