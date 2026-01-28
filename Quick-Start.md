## Quick Start

Minimal PCMCI run:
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

Minimal PCMCI+ run:
```python
from jax_pcmci import PCMCIPlus

pcmci_plus = PCMCIPlus(datahandler, cond_ind_test=ParCorr())
results = pcmci_plus.run(tau_max=3)

contemp_links = results.get_contemporaneous_links()
for src, tgt, stat, pval in contemp_links:
    print(f"X{src}(t) -> X{tgt}(t): stat={stat:.3f}, p={pval:.4f}")
```

Independence tests:
```python
from jax_pcmci import CMIKnn, CMISymbolic, GPDCond

# Example: nonlinear CI testing via PCMCI
pcmci_nl = PCMCI(datahandler, cond_ind_test=CMIKnn(k=10))
results_nl = pcmci_nl.run(tau_max=3)

# Fast symbolic alternative
pcmci_sym = PCMCI(datahandler, cond_ind_test=CMISymbolic(n_symbols=6))
results_sym = pcmci_sym.run(tau_max=3)
```

See [[Examples]] for runnable scripts covering linear, nonlinear, EEG, and benchmarks.
