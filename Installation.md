## Installation

Requirements: Python 3.9+ and a matching JAX build (CPU or GPU).

### Pip
- `pip install jax-pcmci`

### Optional extras
- GPU (CUDA 12): `pip install jax-pcmci[gpu]`
- TPU: `pip install jax-pcmci[tpu]`

### From source
- `git clone https://github.com/Gpgabriel25/JAX-PCMCI.git`
- `pip install -e ".[dev]"`

### JAX GPU note
For GPU/TPU support, install the appropriate `jax` and `jaxlib` wheels per the JAX installation guide: https://github.com/google/jax#installation.
