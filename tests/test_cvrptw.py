"""
CVRP-TW: the Grover oracle is checked exhaustively against the classical
feasibility test, on every basis state of the decision qubits, by a
classical simulation of its reversible gates (x, cx, ccx, mcx).
"""

import itertools

import numpy as np
import pytest

from quantum_or_problems.problems.cvrptw.problem import CVRPTWProblem
from quantum_or_problems.solvers.cvrptw import default_instance


def _classical_run(instructions, bits):
    b = list(bits)
    for inst in instructions:
        g, qs = inst.gate, inst.qubits
        if g == "x":
            b[qs[0]] ^= 1
        elif g == "cx":
            b[qs[1]] ^= b[qs[0]]
        elif g == "ccx":
            b[qs[2]] ^= b[qs[0]] & b[qs[1]]
        elif g == "mcx":
            k = int(inst.params[0])
            b[qs[k]] ^= int(all(b[q] for q in qs[:k]))
        elif g != "barrier":
            raise ValueError(f"non-classical gate {g!r}")
    return b


def _check_oracle(problem, threshold):
    """Oracle output == is_feasible on every decision state, work qubits restored."""
    instructions = problem.get_grover_oracle(threshold).flatten().instructions
    d, n = problem.num_decision_qubits, problem.num_qubits
    marked = 0
    for dec in itertools.product((0, 1), repeat=d):
        out = _classical_run(instructions, list(dec) + [0] * (n - d))
        bits = "".join(map(str, dec))
        expected = problem.is_feasible(bits, threshold)
        assert out[n - 1] == int(expected), (bits, problem.decode(bits), threshold)
        assert out[:d] == list(dec) and not any(out[d : n - 1]), "work qubits not restored"
        marked += expected
    return marked


def _instances():
    yield default_instance()
    for n, seed in [(1, 0), (2, 1), (3, 0), (3, 3)]:
        yield CVRPTWProblem.random(n, seed=seed)
    # a cost matrix different from the travel times
    p = CVRPTWProblem.random(3, seed=1)
    cost = np.array([[0, 3, 1, 2], [1, 0, 3, 1], [2, 2, 0, 3], [1, 1, 2, 0]])
    yield CVRPTWProblem(p.travel_time, p.demands, p.time_windows, p.capacity, cost_matrix=cost)


@pytest.mark.parametrize("problem", list(_instances()), ids=lambda p: p.instance_id)
def test_oracle_marks_exactly_the_feasible_solutions_below_threshold(problem):
    exact = problem.solve_exactly()
    assert _check_oracle(problem, None) > 0
    opt = exact["cost"]
    assert _check_oracle(problem, opt) == 0  # strictly below the optimum: nothing
    assert _check_oracle(problem, opt + 0.5) >= 1  # non-integer threshold
    assert _check_oracle(problem, problem.max_cost + 1) == _check_oracle(problem, None)


def test_default_instance_optimum():
    p = default_instance()
    exact = p.solve_exactly()
    assert exact["cost"] == 8
    assert p.is_feasible(exact["bitstring"], None)
    assert p.decode(exact["bitstring"]) == exact["solution"]


def test_decode_encode_roundtrip_and_cost():
    p = default_instance()
    routes = ((2, 1), (3,))
    bits = p.encode_solution(routes)
    assert len(bits) == p.num_decision_qubits == 8
    assert p.decode(bits) == routes
    tt = p.travel_time
    assert p.cost(routes) == tt[0, 2] + tt[2, 1] + tt[1, 0] + tt[0, 3] + tt[3, 0]
    assert p.cost(((1, 1), (3,))) == float("inf")


def test_violations_are_reported():
    p = CVRPTWProblem(
        travel_time=[[0, 1, 1], [1, 0, 5], [1, 5, 0]],
        demands=[2, 2],
        time_windows=[(0, 10), (0, 3)],
        capacity=3,
    )
    assert p.route_violations(((1, 2),))  # load 4 > 3 and arrival 6 > 3
    assert not p.route_violations(((1,), (2,)))
    assert p.solve_exactly()["solution"] in (((1,), (2,)), ((2,), (1,)))


def test_invalid_instances_are_rejected():
    with pytest.raises(ValueError):
        CVRPTWProblem([[0, 1], [1, 0]], demands=[1, 2], time_windows=[(0, 1)], capacity=2)
    with pytest.raises(ValueError):
        CVRPTWProblem([[0, 1], [1, 0]], demands=[1], time_windows=[(3, 1)], capacity=2)
    with pytest.raises(ValueError):
        CVRPTWProblem([[0, 1.5], [1, 0]], demands=[1], time_windows=[(0, 1)], capacity=2)


def test_qmf_finds_the_optimum_on_the_sparse_numpy_runner():
    """Whole Durr-Hoyer run, 83 qubits: the numpy runner picks its sparse path."""
    import contextlib
    import io
    import random

    from quantum_or_lib.algorithms import QMF
    from quantum_or_lib.core.output import OutputLevel
    from quantum_or_lib.runners.numpy_runner import NumpyFastRunner

    p = default_instance()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        runner = NumpyFastRunner()
        found = 0
        for seed in range(5):
            random.seed(seed)
            np.random.seed(seed)
            result = QMF(p, runner, p.is_feasible).run(
                initial_threshold=p.max_cost + 1, num_shots=100, output_level=OutputLevel.SILENT
            )
            assert p.is_feasible(result.final_best_bitstring, None)
            found += result.final_best_cost == 8
    assert found >= 4  # Durr-Hoyer finds the minimum with high probability
