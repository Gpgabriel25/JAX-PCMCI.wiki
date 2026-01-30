## Parameters

This page summarizes the key parameters used across PCMCI, PCMCI+, and configuration helpers.

### PCMCI.run(...)
- `tau_max`: maximum time lag to test
- `tau_min`: minimum time lag (default `1` for lagged-only links)
- `pc_alpha`: significance for PC condition-selection phase (`None` disables selection)
- `max_conds_dim`: maximum conditioning set size
- `max_conds_py`, `max_conds_px`: max conditions from target/source parents
- `max_subsets`: limit on conditioning subsets tested per parent in PC phase (default `10`)
- `alpha_level`: final significance level for MCI tests
- `fdr_method`: `None`, `fdr_bh`, or `bonferroni`

### PCMCIPlus.run(...)
- `tau_max`: maximum time lag to test
- `tau_min`: minimum time lag (default `0` to include contemporaneous links)
- `pc_alpha`: significance for skeleton discovery
- `max_conds_dim`, `max_conds_py`, `max_conds_px`: conditioning limits
- `max_subsets`: limit on conditioning subsets tested per parent in the PC phase (default `10`)
- `alpha_level`: final significance level for MCI tests
- `fdr_method`: `None`, `fdr_bh`, or `bonferroni`
- `orientation_alpha`: significance for orientation tests (defaults to `pc_alpha`)

### Global configuration (PCMCIConfig)
- `precision`: `'float32'` or `'float64'` (default `'float32'`)
- `parallelization`: `'auto'`, `'vmap'`, `'pmap'`, `'sequential'`
- `random_seed`: reproducibility
- `jit_compile`: enable/disable JIT
- `enable_x64`: enable 64-bit support in JAX (also governs dtype selection; default `False`)
- `memory_efficient`: reduce memory usage
- `batch_size`: batch size for independence tests (when `None`, auto-sizes based on memory)
- `progress_bar`: show progress bar
- `verbosity`: 0–3
- `cache_results`: cache intermediates
- `cache_max_entries`: maximum cached variable-pair slices (default `8192`)
- `gpu_preallocate`: whether JAX preallocates GPU memory (default `True`)
- `gpu_memory_fraction`: fraction of GPU memory to allocate (default `None`)
- `gpu_allocator`: GPU allocator backend, `'platform'` or `'bfc'` (default `None`)
- `compilation_cache_dir`: override JAX compilation cache directory (default `~/.cache/jax_pcmci` when unset)

### Parallel configuration (ParallelConfig)
- `mode`: `'auto'`, `'vmap'`, `'pmap'`, `'sequential'`
- `chunk_size`: batch size for chunked execution
- `n_devices`: number of devices for `pmap`
- `memory_limit_gb`: memory budget for auto chunk sizing
- `progress_callback`: optional progress hook

### Independence tests (common)
All tests share:
- `significance`: `'analytic'`, `'permutation'`, or `'bootstrap'`
- `n_permutations`
- `alpha`
- `random_seed`

For test-specific options, see [[Independence-Tests]].
