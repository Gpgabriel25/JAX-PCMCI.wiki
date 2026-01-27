## Data Format

JAX-PCMCI expects time series data shaped as **(T, N)** where:

- **T** = number of time points
- **N** = number of variables

### Accepted inputs
You can pass any of the following to `DataHandler`:

- **JAX array** with shape (T, N)
- **NumPy array** with shape (T, N)
- **TimeSeriesData** object

### Variable names
If `var_names` is not provided, variables default to `X0, X1, ...`.

### Missing values
You can pass `missing_flag` to `DataHandler` to mark missing values (including `np.nan`).
Internally a boolean mask is built to exclude missing observations.

### Normalization
`DataHandler` can normalize data at load time:

- `normalize=True` or `'zscore'` (default)
- `'minmax'`
- `'robust'`
- `False` or `None`

### Caching and batching
`DataHandler` caches lagged data cubes and (optionally) variable-pair slices when
`PCMCIConfig.cache_results` is enabled. Use:
- `precompute_lagged_data(tau_max)` to warm caches before running PCMCI/PCMCI+.
- `clear_cache()` to free cached lagged and pair slices.
- `get_variable_pair_batch()` for batched extraction of test inputs.

### Minimal example
```python
import jax
from jax_pcmci import DataHandler

T, N = 1000, 5
data = jax.random.normal(jax.random.PRNGKey(0), (T, N))

handler = DataHandler(data, normalize=True)
```
