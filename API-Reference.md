## API Reference

- Main imports (recommended)
  - `from jax_pcmci import PCMCI, PCMCIPlus, DataHandler`
  - `from jax_pcmci import ParCorr, CMIKnn, GPDCond`
  - `from jax_pcmci import PCMCIConfig, set_device, get_device_info`

- Algorithms
  - `PCMCI(...).run(tau_max=..., tau_min=..., pc_alpha=..., max_subsets=..., alpha_level=..., fdr_method=...)`
  - `PCMCIPlus(...).run(tau_max=..., tau_min=0, pc_alpha=..., alpha_level=..., fdr_method=..., orientation_alpha=...)`

- Results
  - `PCMCIResults.val_matrix`, `PCMCIResults.pval_matrix`, `PCMCIResults.graph`
  - `PCMCIResults.adjusted_pvalues`
  - `PCMCIResults.significant_links`, `PCMCIResults.summary()`
  - `PCMCIResults.is_significant()`, `PCMCIResults.get_link_info()`
  - `PCMCIResults.get_parents()`, `PCMCIResults.get_children()`
  - `PCMCIResults.get_contemporaneous_links()`
  - `PCMCIResults.get_lagged_links()`
  - `PCMCIResults.plot_graph()`, `PCMCIResults.plot_time_series_graph()`
  - `PCMCIResults.plot_matrix()`
  - `PCMCIResults.to_networkx()`, `PCMCIResults.to_dict()`

- Utilities
  - `PCMCIConfig`, `get_config()`, `set_device()`, `get_device_info()`
  - `ParallelConfig`, `parallel_map()`
  - `batch_independence_tests()`, `benchmark_parallel_modes()`
  - `chunked_vmap()`, `get_optimal_chunk_size()`
  - `DataHandler`, `TimeSeriesData`
  - `DataHandler.precompute_lagged_data()`, `DataHandler.clear_cache()`
  - `DataHandler.get_variable_pair_batch()`
  - `precompile.precompile_pcmci()`, `precompile.warmup_common_configs()`
  - `precompile.clear_cache()`
