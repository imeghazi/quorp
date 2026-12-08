"""
The legacy encodings (encodings/legacy, before the batch decoders) still
decode as the current ones, one bitstring at a time, and importing them
leaves the current encodings' names untouched.
"""

import numpy as np
import pytest

from quantum_or_problems.problems.travelling_salesman.encodings import TSPEncoding
from quantum_or_problems.problems.travelling_salesman.encodings import legacy
from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem

assert legacy.__all__  # importing the package registers the legacy_* names

NAMES = ["miller", "lehmer", "gray_trotter", "random", "group", "truncated_group"]


@pytest.mark.parametrize("name", NAMES)
def test_legacy_decodes_as_current(name):
    for n in (5, 8, 13):
        current = TSPEncoding.from_name(name, n)
        old = TSPEncoding.from_name(f"legacy_{name}", n)
        assert type(current).__module__.split(".")[-2] != "legacy"
        assert old.num_qubits(n) == current.num_qubits(n)
        rng = np.random.default_rng(n)
        for _ in range(100):
            bits = "".join(rng.choice(["0", "1"], size=current.num_qubits(n)))
            assert old.decode(bits, n) == current.decode(bits, n), (n, bits)


@pytest.mark.parametrize("name", NAMES)
def test_legacy_costs_row_by_row(name):
    n = 7
    problem = TSPProblem.load(size=n, seed=1, encoding=TSPEncoding.from_name(f"legacy_{name}", n))
    bits = np.random.default_rng(1).integers(0, 2, size=(50, problem.num_qubits), dtype=np.uint8)
    assert problem.encoding.decode_batch(bits, n) is None
    strings = ["".join(map(str, row)) for row in bits]
    np.testing.assert_array_equal(problem.costs_from_bits(bits), problem.costs(strings))
