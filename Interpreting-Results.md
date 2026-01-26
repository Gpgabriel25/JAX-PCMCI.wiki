## Interpreting Results

`PCMCIResults` provides raw matrices, significance masks, and convenience helpers.

### Core matrices
- `val_matrix` (shape: N × N × (tau_max+1))
  - Test statistic for link $X_i(t-\tau) \to X_j(t)$.
- `pval_matrix` (shape: N × N × (tau_max+1))
  - Raw p-values before multiple-testing correction.
- `adjusted_pvalues`
  - P-values after applying `fdr_method` (if any).

### Significance
- `graph` is a binary adjacency tensor computed from `adjusted_pvalues < alpha_level`.
- The diagonal at $\tau=0$ is always zero (no self-links at the same time point).

### Link helpers
- `significant_links`: list of `(source, target, lag, stat, pval)` sorted by |stat|.
- `get_contemporaneous_links()`: links with $\tau=0$.
- `get_lagged_links()`: links with $\tau>0$.
- `get_parents(variable)`, `get_children(variable)`.
- `get_link_info(source, target, lag)`.
- `is_significant(source, target, lag)`.

### Interpretation tips
- For **ParCorr**, the statistic is a partial correlation in $[-1, 1]$.
- For **CMIKnn** and **GPDCond**, the statistic is non-negative (larger implies stronger dependence).
- Consider `fdr_method='fdr_bh'` for large-scale testing.
- PCMCI (default `tau_min=1`) only returns lagged links; PCMCI+ (`tau_min=0`) can include contemporaneous links.

### Visualization
- `plot_graph()` for a causal network plot.
- `plot_time_series_graph()` to show time-lag structure explicitly.
- `plot_matrix(matrix='val'|'pval')` for heatmaps.
