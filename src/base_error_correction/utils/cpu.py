import os

def usable_cpus(cap=None):
    """min(allocated CPUs, cap). Cap defaults to $POLISH_MAX_WORKERS or 8."""
    cap = cap or int(os.environ.get("POLISH_MAX_WORKERS", 8))
    n = int(os.environ.get("SLURM_CPUS_PER_TASK", 0))
    if not n:
        try:
            n = len(os.sched_getaffinity(0))
        except AttributeError:
            n = os.cpu_count() or 1
    return max(1, min(n, cap))
