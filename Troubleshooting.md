## Troubleshooting

- JAX install issues: ensure `jax` and `jaxlib` match your CUDA/cuDNN versions; see the JAX install guide.
- GPU not used: confirm `jax.devices()` shows a GPU; ensure CUDA toolkit and drivers are available.
- Shape errors: data should be (T, N) with time on the first axis; check lags and `alpha` values.
- Performance: prefer JIT-compiled paths; run examples once to warm up compilation.
- Reproducibility: set PRNG seeds where applicable; document `alpha`/lag settings.
