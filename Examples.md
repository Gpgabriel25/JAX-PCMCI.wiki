## Examples

- example_linear_var.py: linear VAR synthetic data.
- example_nonlinear.py: nonlinear synthetic data.
- example_pcmci_plus.py: PCMCI+ usage.
- example_eeg_connectivity.py: EEG connectivity demo.
- example_benchmarks.py: performance benchmarks.
- benchmark_pcmci_speed.py: end-to-end PCMCI/PCMCI+ benchmark.
- benchmark.py: CLI benchmark runner (single algorithm, repeats).
- benchmark_pcmci.py: PCMCI phase-timed benchmark.
- benchmark_pcmci_plus.py: PCMCI+ end-to-end benchmark.

Run any example from the repo root, e.g.:
`python examples/example_linear_var.py`

Benchmark environment knobs (optional):
- `PCMCI_BENCH_DEVICE`: `auto`, `cpu`, `gpu`, `tpu`
- `PCMCI_BENCH_PRECISION`: `float32` or `float64`
- `PCMCI_BENCH_SKIP_CMI`: `1` to skip CMI-kNN section
- `PCMCI_BENCH_TIMEOUT`: per-section timeout in seconds

Speed benchmark environment knobs (optional):
- `PCMCI_SPEED_T_VALUES`: comma-separated list of T values
- `PCMCI_SPEED_N_VALUES`: comma-separated list of N values
- `PCMCI_SPEED_TAU_MAX`: maximum lag
- `PCMCI_SPEED_PC_ALPHA`: PC alpha
- `PCMCI_SPEED_DEVICE`: `cpu`, `gpu`, `tpu`, `auto`

Notes:
- `examples/benchmark_pcmci_speed.py` writes results to `benchmark_results.csv` in the repo root.
