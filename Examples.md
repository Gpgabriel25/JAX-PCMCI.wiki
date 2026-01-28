## Examples

- example_linear_var.py: linear VAR synthetic data.
- example_nonlinear.py: nonlinear synthetic data.
- example_pcmci_plus.py: PCMCI+ usage.
- example_eeg_connectivity.py: EEG connectivity demo.
- example_benchmarks.py: performance benchmarks.
- benchmark_pcmci_speed.py: end-to-end PCMCI/PCMCI+ benchmark.

Run any example from the repo root, e.g.:
`python examples/example_linear_var.py`

Benchmark environment knobs (optional):
- `PCMCI_BENCH_DEVICE`: `auto`, `cpu`, `gpu`, `tpu`
- `PCMCI_BENCH_PRECISION`: `float32` or `float64`
- `PCMCI_BENCH_SKIP_CMI`: `1` to skip CMI-kNN section
- `PCMCI_BENCH_TIMEOUT`: per-section timeout in seconds

Speed benchmark environment knobs (optional):
- `PCMCI_SPEED_T`: time points
- `PCMCI_SPEED_N`: variables
- `PCMCI_SPEED_TAU_MAX`: maximum lag
- `PCMCI_SPEED_PC_ALPHA`: PC alpha
- `PCMCI_SPEED_ALPHA_LEVEL`: MCI alpha
- `PCMCI_SPEED_MAX_CONDS_DIM`: max conditioning set size
- `PCMCI_SPEED_DEVICE`: `cpu`, `gpu`, `tpu`, `auto`
- `PCMCI_SPEED_WARMUP`: `1` to run a warmup pass
