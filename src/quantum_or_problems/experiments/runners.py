"""
quantum_or_problems/experiments/runners.py

Runner selection by name, as written in experiment specs:

    runner: numpy
    runner: {name: aer_mps, max_memory_mb: 4096}
"""

import os

from quantum_or_problems.experiments.registry import SpecError

RUNNER_NAMES = ("numpy", "aer", "aer_mps", "pennylane", "myqlm", "matcha")


def make_runner(spec):
    """
    Build a runner from a spec entry.

    Args:
        spec: runner name, or a dict {name: ..., **constructor kwargs}.

    Returns:
        A runner instance.
    """
    if isinstance(spec, str):
        name, opts = spec, {}
    else:
        opts = dict(spec)
        name = opts.pop("name")

    if name == "numpy":
        from quantum_or_lib.runners import NumpyFastRunner

        return NumpyFastRunner(**opts)

    if name in ("aer", "aer_mps"):
        from quantum_or_lib.runners import AerRunner

        if name == "aer_mps":
            opts.setdefault("method", "matrix_product_state")
        # On SLURM, use the allocated CPUs unless told otherwise.
        cpus = os.environ.get("SLURM_CPUS_PER_TASK")
        if cpus and "max_parallel_threads" not in opts:
            opts["max_parallel_threads"] = int(cpus)
        return AerRunner(**opts)

    if name == "pennylane":
        from quantum_or_lib.runners import PennyLaneRunner

        return PennyLaneRunner(**opts)

    if name == "myqlm":
        from quantum_or_lib.runners import MyQlmRunner

        return MyQlmRunner(**opts)

    if name == "matcha":
        from quantum_or_lib.runners import MatchaRunner

        return MatchaRunner(**opts)

    raise SpecError(f"Unknown runner {name!r}. Available: {list(RUNNER_NAMES)}")
