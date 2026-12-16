"""Egyptian Real Estate Price Intelligence System."""
import os

# Parallelism comes from joblib (n_jobs=-1 across CV folds / candidates). Letting the BLAS library
# also spawn a thread per core oversubscribes the CPU and made Logistic Regression ~50x slower.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
