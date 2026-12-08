"""
Several points at once (FVQE.evaluate on a list of points ->
runner.execute_compiled on a list of parameter dicts, vectorized by
NumpyFastRunner -> TSPProblem.costs_from_bits on Counts.bits ->
MillerEncoding.decode_batch, with or without numba) give exactly what one
point and one bitstring at a time give. The compiled decoders of the
other encodings (_numba_decode) give what their decode gives.
"""

import hashlib
import math

import numpy as np
import pytest
from quantum_or_lib.algorithms import FVQE, CVaRVQE
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.runners import NumpyFastRunner

from quantum_or_problems.problems.travelling_salesman.algorithms.iterative import Iterative
from quantum_or_problems.problems.travelling_salesman.encodings import TSPEncoding
from quantum_or_problems.problems.travelling_salesman.encodings import _miller_numba, _numba_decode
from quantum_or_problems.problems.travelling_salesman.encodings.miller import MillerEncoding
from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem

ENCODINGS = ["miller", "lehmer", "gray_trotter", "random", "group", "truncated_group"]


def _strings(bits):
    return ["".join(map(str, row)) for row in bits]


@pytest.mark.parametrize("use_numba", [False, True])
def test_miller_decode_batch_matches_decode(use_numba):
    if use_numba and not _miller_numba.AVAILABLE:
        pytest.skip("numba not installed (extra 'fast')")
    enc = MillerEncoding()
    enc.use_numba = use_numba
    rng = np.random.default_rng(0)
    for n in range(3, 59):
        bits = rng.integers(0, 2, size=(400, enc.num_qubits(n)), dtype=np.uint8)
        expected = np.array([enc.decode(s, n) for s in _strings(bits)])
        np.testing.assert_array_equal(enc.decode_batch(bits, n), expected, err_msg=f"n={n}")


def _bits_of(value: int, q: int, lsb_first: bool = False) -> np.ndarray:
    row = [(value >> (q - 1 - j)) & 1 for j in range(q)]
    return np.array(row[::-1] if lsb_first else row, dtype=np.uint8)


def _boundary_rows(encoding, n, q):
    """Bitstrings around n! (the reduction mod n!, cycle-walking) and the extremes."""
    lsb_first = encoding == "random"
    values = {0, (1 << q) - 1}
    values |= {v for v in (math.factorial(n) + d for d in (-2, -1, 0, 1, 2)) if 0 <= v < 1 << q}
    return np.array([_bits_of(v, q, lsb_first) for v in sorted(values)])


NUMBA_ENCODINGS = ["lehmer", "gray_trotter", "random", "truncated_group", "group"]


@pytest.mark.skipif(not _numba_decode.AVAILABLE, reason="numba not installed (extra 'fast')")
@pytest.mark.parametrize("encoding", NUMBA_ENCODINGS)
def test_decode_batch_matches_decode(encoding):
    rng = np.random.default_rng(0)
    first = 3 if "group" in encoding else 2
    for n in [*range(first, 33), 42, 58]:
        enc = TSPEncoding.from_name(encoding, n)
        enc.decode_cache_size = 0
        q = enc.num_qubits(n)
        bits = np.vstack([rng.integers(0, 2, size=(200, q), dtype=np.uint8), _boundary_rows(encoding, n, q)])
        expected = np.array([enc.decode(s, n) for s in _strings(bits)])
        np.testing.assert_array_equal(enc.decode_batch(bits, n), expected, err_msg=f"n={n}")


@pytest.mark.skipif(not _numba_decode.AVAILABLE, reason="numba not installed (extra 'fast')")
def test_numba_blake2b_matches_hashlib():
    rng = np.random.default_rng(1)
    work, out = np.zeros(16, np.uint64), np.zeros(64, np.uint8)
    for n in range(1, 129):
        for digest_size in (1, 7, 8, 11, 33, 64):
            msg = np.zeros(128, np.uint8)
            msg[:n] = rng.integers(0, 256, n)
            _numba_decode.blake2b(msg, n, digest_size, work, out)
            expected = hashlib.blake2b(bytes(msg[:n]), digest_size=digest_size).digest()
            assert bytes(out[:digest_size]) == expected, (n, digest_size)


@pytest.mark.parametrize("encoding", NUMBA_ENCODINGS)
def test_decode_batch_without_numba_falls_back_to_rows(encoding, monkeypatch):
    monkeypatch.setattr(_numba_decode, "AVAILABLE", False)
    n = 6
    problem = TSPProblem.load(size=n, seed=1, encoding=TSPEncoding.from_name(encoding, n))
    bits = np.random.default_rng(1).integers(0, 2, size=(50, problem.num_qubits), dtype=np.uint8)
    assert problem.encoding.decode_batch(bits, n) is None
    np.testing.assert_array_equal(problem.costs_from_bits(bits), problem.costs(_strings(bits)))


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_costs_from_bits_matches_costs(encoding):
    n = 7
    problem = TSPProblem.load(size=n, seed=1, encoding=TSPEncoding.from_name(encoding, n))
    bits = np.random.default_rng(1).integers(0, 2, size=(300, problem.num_qubits), dtype=np.uint8)
    np.testing.assert_array_equal(problem.costs_from_bits(bits), problem.costs(_strings(bits)))


def test_costs_from_bits_follows_iterative_moves():
    n = 9
    problem = TSPProblem.load(size=n, seed=2, encoding=TSPEncoding.from_name("miller", n))
    it = Iterative(problem, NumpyFastRunner())
    problem.decode = it._decode_with_moves
    rng = np.random.default_rng(2)
    it._set_moves([rng.permutation(n) for _ in range(5)])
    bits = rng.integers(0, 2, size=(200, problem.num_qubits), dtype=np.uint8)
    np.testing.assert_array_equal(problem.costs_from_bits(bits), problem.costs(_strings(bits)))
    # decode patched without a tour_map: the row-by-row path is used
    problem.tour_map = None
    np.testing.assert_array_equal(problem.costs_from_bits(bits), problem.costs(_strings(bits)))


class _LoopRunner(NumpyFastRunner):
    """NumpyFastRunner running the points of a list one at a time, as runners
    without a multi-point implementation do."""

    def _execute_points(self, compiled, params_list, shots):
        one = super()._execute_points
        return [one(compiled, [params], shots)[0] for params in params_list]


def test_execute_compiled_points_match_one_by_one():
    n = 8
    problem = TSPProblem.load(size=n, seed=0, encoding=TSPEncoding.from_name("miller", n))
    alg = FVQE(problem, NumpyFastRunner())
    alg.run(max_eval=1, num_shots=10, output_level=OutputLevel.SILENT)  # compiles
    thetas = np.random.default_rng(3).uniform(-4, 4, size=(5, problem.num_qubits))
    params = [dict(zip(alg._param_names, theta.tolist())) for theta in thetas]
    np.random.seed(7)
    together = alg.runner.execute_compiled(alg._compiled_circuit, params, 50)
    np.random.seed(7)
    for counts, p in zip(together, params):
        one = alg.runner.execute_compiled(alg._compiled_circuit, p, 50)
        assert list(counts.items()) == list(one.items())  # same order too
        np.testing.assert_array_equal(counts.bits, one.bits)


@pytest.mark.parametrize("encoding", ["miller", "lehmer"])
@pytest.mark.parametrize("inner", ["fvqe", "cvar_vqe"])
def test_iterative_run_identical_to_per_point_path(encoding, inner):
    n = 10
    out = []
    for runner in (NumpyFastRunner(), _LoopRunner()):
        problem = TSPProblem.load(size=n, seed=4, encoding=TSPEncoding.from_name(encoding, n))
        np.random.seed(11)
        res = Iterative(problem, runner, inner=inner).run(
            n_rounds=3, max_eval=8, num_shots=40, output_level=OutputLevel.SILENT
        )
        out.append(res)
    a, b = out
    for key in ("energy_history", "best_cost_history", "n_circuit_executions_history"):
        assert a.histories[key] == b.histories[key], key
    np.testing.assert_array_equal(a.final_params, b.final_params)
    assert a.final_counts == b.final_counts
    assert a.final_best_bitstring == b.final_best_bitstring
    assert a.extra["round_best_costs"] == b.extra["round_best_costs"]


def test_cvar_evaluate_points_match_one_by_one():
    n = 8
    problem = TSPProblem.load(size=n, seed=5, encoding=TSPEncoding.from_name("miller", n))
    alg = CVaRVQE(problem, NumpyFastRunner(), alpha=0.2)
    alg.run(max_eval=1, num_shots=30, output_level=OutputLevel.SILENT)
    thetas = np.random.default_rng(6).uniform(-3, 3, size=(4, problem.num_qubits))
    np.random.seed(9)
    together = alg.evaluate(thetas)
    np.random.seed(9)
    one = [alg.evaluate(t) for t in thetas]
    for x, y in zip(together, one):
        assert (x.cost, x.best_cost, x.counts, x.extra) == (y.cost, y.best_cost, y.counts, y.extra)
