## Independence Tests

JAX-PCMCI ships four conditional independence tests. All inherit from
`CondIndTest` and share common parameters:

- `significance`: `'analytic'`, `'permutation'`, or `'bootstrap'`
- `n_permutations`: number of permutations (used for permutation testing)
- `alpha`: significance level
- `random_seed`: reproducibility

### ParCorr (Partial Correlation)
Best for linear-Gaussian relationships and fast analytic p-values.

Key parameters:
- `robust`: use robust regression residuals (slower, more outlier resistant)

### CMIKnn (Conditional Mutual Information with k-NN)
Nonlinear test based on k-NN distances.

Key parameters:
- `k`: number of neighbors
- `metric`: `'chebyshev'` (default, KSG) or `'euclidean'`
- `standardize`: standardize inputs before distance calculations
- `significance`: `'analytic'` (default, chi-squared) or `'permutation'` (higher accuracy)
- `n_permutations`: number of permutations (only used when `significance='permutation'`)

### GPDCond (Gaussian Process Distance Correlation)
Nonlinear test using GP residuals + distance correlation.

Key parameters:
- `kernel`: `'rbf'`, `'matern32'`, `'matern52'`, or a custom callable
- `length_scale`, `noise_var`: GP hyperparameters

Usage:
```python
from jax_pcmci import CMIKnn

# Analytic p-values (default)
test = CMIKnn(k=10)

# Permutation testing (higher accuracy, slower)
# test = CMIKnn(k=10, significance='permutation', n_permutations=200)
```

### CMISymbolic (Symbolic Conditional Mutual Information)
Fast discretized CMI estimator for nonlinear dependencies.

Key parameters:
- `n_symbols`: number of symbols/bins used for discretization
- `significance`: `'analytic'` or `'permutation'`
- `n_permutations`: used only when `significance='permutation'`

Usage:
```python
from jax_pcmci import CMISymbolic

test = CMISymbolic(n_symbols=6)
```
