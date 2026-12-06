"""
Regenerate the end-to-end references used by tests/test_e2e_regression.py:
seeded FVQE and IterativeFVQE runs on small random instances, one per
encoding. Run ONLY on reference code (see make_golden.py):

    python tests/data/make_e2e_golden.py
"""

import gzip
import json
import os

import numpy as np

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "e2e_golden.json.gz")

ENCODINGS = ["lehmer", "gray_trotter", "random", "miller", "truncated_group", "group"]
SIZES = [6, 9]


def run_case(algo: str, encoding: str, n: int) -> dict:
    """One seeded run; the global numpy RNG drives the sampler."""
    from quantum_or_lib.algorithms.fvqe import FVQE
    from quantum_or_lib.core.output import OutputLevel
    from quantum_or_lib.runners import NumpyFastRunner

    from quantum_or_problems.problems.travelling_salesman.algorithms.iterative_fvqe import (
        IterativeFVQE,
    )
    from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem

    problem = TSPProblem.load(size=n, seed=3, encoding=encoding)
    np.random.seed(2024)
    if algo == "fvqe":
        result = FVQE(problem, NumpyFastRunner()).run(
            max_eval=6, num_shots=60, output_level=OutputLevel.SILENT
        )
        tour = problem.decode(result.final_best_bitstring)
    else:
        alg = IterativeFVQE(problem, NumpyFastRunner(), "best_sol")
        result = alg.run(
            n_rounds=4, max_eval=4, num_shots=60, output_level=OutputLevel.SILENT
        )
        tour = alg.decode(result.final_best_bitstring)
    h = result.histories
    return {
        "energy_history": [float(x) for x in h["energy_history"]],
        "best_cost_history": [float(x) for x in h["best_cost_history"]],
        "n_circuit_executions_history": list(h["n_circuit_executions_history"]),
        "final_params": [float(x) for x in result.final_params],
        "final_best_bitstring": result.final_best_bitstring,
        "final_best_cost": float(result.final_best_cost),
        "tour": [int(c) for c in tour],
        "extra": result.extra,
    }


def main():
    data = {}
    for algo in ["fvqe", "ifvqe"]:
        for enc in ENCODINGS:
            for n in SIZES:
                data[f"{algo}/{enc}/{n}"] = run_case(algo, enc, n)
                print(algo, enc, n, flush=True)
    with gzip.open(OUT, "wt") as f:
        json.dump(data, f)


if __name__ == "__main__":
    main()
