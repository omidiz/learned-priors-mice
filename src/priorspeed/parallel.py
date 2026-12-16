"""Helpers to use every CPU core and to split work across several Kaggle notebooks."""
from __future__ import annotations

import os

# One BLAS thread per worker process: with N processes on N cores, letting each
# process also start N BLAS threads would oversubscribe the CPU and run slower.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


def n_cores() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def shard(items, shard_id: int, n_shards: int):
    """Deterministic round-robin split: notebook `shard_id` (0-based) of `n_shards`."""
    if not 0 <= shard_id < n_shards:
        raise ValueError("need 0 <= shard_id < n_shards")
    return items[shard_id::n_shards]


def pmap(func, items, n_jobs: int | None = None, desc: str = ""):
    """Run func over items on all cores (separate processes), in order, with progress."""
    from joblib import Parallel, delayed

    n_jobs = n_jobs or n_cores()
    print(f"{desc}: {len(items)} jobs on {n_jobs} cores", flush=True)
    return Parallel(n_jobs=n_jobs, backend="loky", verbose=5, batch_size="auto")(
        delayed(func)(x) for x in items)
