## Troubleshooting

- JAX install issues: ensure `jax` and `jaxlib` match your CUDA/cuDNN versions; see the JAX install guide.
- GPU not used: confirm `jax.devices()` shows a GPU; ensure CUDA toolkit and drivers are available.
- Shape errors: data should be (T, N) with time on the first axis; check lags and `alpha` values.
- Performance: prefer JIT-compiled paths; run examples once to warm up compilation. For repeated runs, consider `jax_pcmci.precompile.warmup_common_configs()`.
- Compilation cache: override with `PCMCIConfig.compilation_cache_dir` or set `JAX_COMPILATION_CACHE_DIR` before the first JAX call.
- GPU memory: tune `PCMCIConfig.gpu_preallocate`, `gpu_memory_fraction`, or `gpu_allocator` if you see OOM issues.
- Reproducibility: set PRNG seeds where applicable; document `alpha`/lag settings.
