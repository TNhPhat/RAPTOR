"""Exercise UMAP mathematics without native-JIT memory pressure in unit tests."""

import os

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
