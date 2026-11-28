"""Shared parallelism cap, to avoid oversubscribing shared compute nodes.

Several stages parallelise with ``n_jobs=-1`` (joblib ``Parallel`` for the GAM
adjustment, ``XGBClassifier``/``RandomForestClassifier``/``permutation_importance``
for model fitting). On a many-core node that requests every logical CPU, which —
combined with multi-threaded BLAS inside each worker — can wildly oversubscribe the
machine. :func:`capped_n_jobs` mirrors ``n_jobs=-1`` (use all cores) but never
exceeds a sensible cap (default 100).
"""

import os

#: Default upper bound on the number of parallel jobs.
MAX_N_JOBS = 100


def capped_n_jobs(limit: int | None = None) -> int:
    """Return the number of parallel jobs to use, capped to avoid oversubscription.

    Equivalent to ``n_jobs=-1`` (all available CPUs) but clamped to ``limit`` so a
    single stage never grabs more than ``limit`` cores on a shared node.

    Parameters
    ----------
    limit : int | None, optional
        Upper bound on the job count. When ``None`` (the default), the bound is
        read from the ``IRON_MAX_JOBS`` environment variable, falling back to
        :data:`MAX_N_JOBS` (100).

    Returns
    -------
    int
        ``min(available_cpus, limit)``, never below 1. The available-CPU count
        respects CPU affinity (e.g. ``taskset``) where the platform supports it.
    """
    if limit is None:
        limit = int(os.environ.get("IRON_MAX_JOBS", MAX_N_JOBS))
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:  # not available on every platform
        available = os.cpu_count() or 1
    return max(1, min(available, limit))
