"""IterativeFVQE stop reasons, counters and counts_history recording."""

import numpy as np
import pytest
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.runners import NumpyFastRunner

from quantum_or_problems.problems.travelling_salesman.algorithms.iterative_fvqe import (
    IterativeFVQE,
)
from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem


def _run(base="best_sol", record=True, **kw):
    problem = TSPProblem.load(size=9, seed=1, encoding="lehmer")
    alg = IterativeFVQE(problem, NumpyFastRunner(), base)
    alg.record_counts_history = record
    np.random.seed(7)
    args = dict(n_rounds=6, max_eval=5, num_shots=40, output_level=OutputLevel.SILENT)
    args.update(kw)
    return problem, alg, alg.run(**args)


@pytest.mark.parametrize("base", ["best_sol", "sample"])
def test_counters_add_up(base):
    problem, alg, r = _run(base)
    x, h, n = r.extra, r.histories, problem.n_cities
    rounds = x["num_rounds_used"]
    # one batch per circuit execution, plus each round's final evaluation
    assert x["n_samples_total"] == 40 * (sum(h["n_circuit_executions_history"]) + rounds)
    assert x["round_lengths"] == [5] * rounds or x["stop_reason"] != "max_rounds"
    assert x["n_cost_evals_total"] == x["n_samples_total"] + x["n_2opt_pairs_tested"]
    if base == "best_sol":
        sweeps = rounds if x["stop_reason"] == "no_2opt" else rounds - 1
        assert x["n_2opt_pairs_tested"] == sweeps * n * (n - 1) // 2
    assert x["n_2opt_moves"] == rounds - 1  # one move between consecutive rounds
    assert x["best_sampled_cost"] <= r.final_best_cost + 1e-12
    # the reported tour is the best round's bitstring, decoded with its moves
    assert problem.cost(alg.decode(r.final_best_bitstring)) == pytest.approx(r.final_best_cost)


def test_max_total_iters_caps_the_sum():
    _, _, r = _run(n_rounds=50, max_total_iters=12)
    assert sum(r.extra["round_lengths"]) <= 12
    assert r.extra["stop_reason"] in ("max_total_iters", "no_2opt")


def test_round_patience_stops():
    _, _, r = _run(n_rounds=50, round_patience=1)
    x = r.extra
    assert x["stop_reason"] in ("round_patience", "no_2opt")
    if x["stop_reason"] == "round_patience":
        assert x["num_rounds_used"] - 1 - x["best_round"] >= 1


def test_counts_history_only_when_recorded():
    _, _, kept = _run(record=True)
    _, _, dropped = _run(record=False)
    assert len(kept.histories["counts_history"]) == len(kept.histories["energy_history"])
    assert "counts_history" not in dropped.histories
    # Recording does not change the run itself.
    assert kept.histories["energy_history"] == dropped.histories["energy_history"]
