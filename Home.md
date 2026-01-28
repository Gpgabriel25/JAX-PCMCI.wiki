## JAX-PCMCI

JAX-accelerated causal discovery for time series using PCMCI and PCMCI+. Includes ParCorr, CMIKnn, CMISymbolic, and GPDCond independence tests, plus parallel helpers and ready-to-run examples.

### Start here
- [[Installation]]
- [[Quick-Start]]
- [[Data-Format]]
- [[Parameters]]
- [[Interpreting-Results]]
- [[Examples]]
- [[Algorithms]]
- [[Independence-Tests]]
- [[API-Reference]]
- [[References]]
- [[Troubleshooting]]

### Quick snippet
```python
import jax
import jax.numpy as jnp
from jax_pcmci import PCMCI, ParCorr, DataHandler

key = jax.random.PRNGKey(42)
T, N = 1000, 5
data = jax.random.normal(key, (T, N))

datahandler = DataHandler(data, normalize=True)
pcmci = PCMCI(datahandler, cond_ind_test=ParCorr())
results = pcmci.run(tau_max=3, pc_alpha=0.05)

print(results.summary())
```
