"""
miller94 with quantum decoding (Miller94Encoding, decoding="quantum":
decoder_circuit in the ansatz) and the HOBO cost of a binary position
register (encodings/_position_register.py): the decoder reproduces decode on every bitstring, the
HOBO equals the tour cost, and the full-quantum circuit gives the same
outcome distribution and mean energy as measuring the miller94 qubits and
decoding them classically.
"""

import itertools

import numpy as np
import pytest
from quantum_or_lib.runners import NumpyFastRunner
from quantum_or_lib.runners._hamiltonian import expectation_from_counts

from quantum_or_problems.problems.travelling_salesman.encodings import TSPEncoding
from quantum_or_problems.problems.travelling_salesman.encodings._position_register import (
    hobo_energies,
    hobo_pauli,
    hobo_terms,
    positions_to_tour,
    register_width,
)
from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem

# The lib's sparse statevector (lib main >= 2eb0a80; not on lib dev).
_sparse = pytest.importorskip("quantum_or_lib.runners._sparse")


def _run_basis(circuit, x_bits, R):
    """The decoder on |0>_pos |x>: returns (pos bits, x bits) of the output basis state."""
    state = _sparse.SparseState(circuit.num_qubits)
    for j, b in enumerate(x_bits):
        if b:
            state.x(R + j)
    flat = circuit.flatten()
    for inst in flat.instructions:
        if inst.gate == "x":
            state.x(inst.qubits[0])
        elif inst.gate == "cswap":
            state.swap(inst.qubits[1], inst.qubits[2], inst.qubits[:1])
        else:
            raise AssertionError(inst.gate)
    assert len(state.amps) == 1
    row = state.rows[0]
    return row[:R], row[R:]


def test_decoder_matches_decode_on_every_bitstring():
    for n in range(3, 9):
        enc = TSPEncoding.from_name("miller94", n)
        D, R = enc.num_qubits(n), n * register_width(n)
        circuit = enc.decoder_circuit(n)
        assert circuit.num_qubits == R + D
        for x in range(2**D):
            bits = [int(c) for c in format(x, f"0{D}b")]
            pos, xs = _run_basis(circuit, bits, R)
            assert list(xs) == bits
            tour = positions_to_tour(pos[None, :], n)
            assert tour is not None and list(tour[0]) == enc.decode("".join(map(str, bits)), n), (n, x)


@pytest.mark.parametrize("n", range(3, 10))
def test_hobo_equals_tour_cost(n):
    rng = np.random.default_rng(n)
    W = rng.random((n, n)) * (1 - np.eye(n))  # asymmetric
    problem = TSPProblem(W)
    w = register_width(n)
    terms = hobo_terms(W)
    pauli = hobo_pauli(W)
    tours = [rng.permutation(n) for _ in range(30)]
    bits = np.zeros((len(tours), n * w), dtype=np.uint8)
    for r, t in enumerate(tours):
        for p, c in enumerate(t):
            bits[r, c * w:(c + 1) * w] = [(p >> (w - 1 - j)) & 1 for j in range(w)]
    energies = hobo_energies(terms, bits)
    for r, t in enumerate(tours):
        assert energies[r] == pytest.approx(problem.cost(list(t)), abs=1e-9)
        one_shot = {"".join(map(str, bits[r])): 1}
        assert expectation_from_counts(one_shot, pauli) == pytest.approx(energies[r], abs=1e-9)
    assert len(terms.coefs) <= n * (n - 1) // 2 * 4**w


def test_full_quantum_distribution_equals_classical_decoding():
    n = 6
    base = TSPProblem.load(size=n, seed=1, encoding="miller94")
    q = TSPProblem.load(size=n, seed=1, encoding="miller94", decoding="quantum")
    R, D, p = q.num_decision_qubits, base.num_qubits, 2
    assert q.num_qubits == R + D
    theta = np.random.default_rng(0).uniform(0, np.pi, D * p)

    # full quantum: ansatz + decoder on R + D qubits, distribution of the registers
    qc = q.get_fvqe_state_preparation()
    q.get_ansatz()(qc, theta, q.num_qubits, p)
    state = _sparse.simulate(qc.flatten(), float)
    quantum = {}
    for row, pr in zip(state.rows, state.probabilities()):
        tour = tuple(positions_to_tour(row[None, :R], n)[0])
        quantum[tour] = quantum.get(tour, 0.0) + pr

    # classical decoding: ansatz alone on D qubits, decode each outcome
    qc2 = base.get_fvqe_state_preparation()
    base.encoding.ansatz(qc2, theta, D, p)
    state2 = _sparse.simulate(qc2.flatten(), float)
    classical = {}
    for row, pr in zip(state2.rows, state2.probabilities()):
        tour = tuple(base.decode("".join(map(str, row))))
        classical[tour] = classical.get(tour, 0.0) + pr

    assert quantum.keys() == classical.keys()
    for t in quantum:
        assert quantum[t] == pytest.approx(classical[t], abs=1e-12)
    e_quantum = sum(pr * base.cost(list(t)) for t, pr in quantum.items())
    exact = NumpyFastRunner().expectation_value(qc, q.get_hamiltonian())
    assert exact == pytest.approx(e_quantum, abs=1e-9)


def test_problem_interface():
    q = TSPProblem.load(size=5, seed=0, encoding="miller94:quantum")
    classical = TSPProblem.load(size=5, seed=0, encoding="miller94")
    D = classical.num_qubits
    assert q.encoding.decoding == "quantum" and q.encoding.label == "miller94:quantum"
    assert q.num_decision_qubits == 15
    assert q.num_qubits == 15 + D
    assert len(q.get_initial_params(2)) == 2 * D
    assert len(q.get_hamiltonian()) > 1 and classical.get_hamiltonian() == []
    regs_all = []
    for x in itertools.islice(itertools.product("01", repeat=D), 8):
        tour = classical.decode("".join(x))
        w = register_width(5)
        regs = "".join(format(tour.index(c), f"0{w}b") for c in range(5))
        assert q.encoding.encode(tour, 5) == regs
        assert q.decode(regs) == tour
        assert q.costs([regs])[0] == pytest.approx(q.cost(tour))
        regs_all.append(regs)
    bits = np.array([[int(c) for c in r] for r in regs_all], dtype=np.uint8)
    np.testing.assert_allclose(q.costs_from_bits(bits), q.costs(regs_all))
    # Counts.bits rows hold one clbit per qubit: the unmeasured ones are ignored
    wide = np.hstack([bits, np.zeros((len(bits), D), dtype=np.uint8)])
    np.testing.assert_allclose(q.costs_from_bits(wide), q.costs(regs_all))


def test_decoding_modes():
    assert TSPEncoding.from_name("miller94", 5).decoding == "classical"
    assert TSPEncoding.from_name("miller94", 5, decoding="quantum").decoding == "quantum"
    with pytest.raises(ValueError):
        TSPEncoding.from_name("miller96", 5, decoding="quantum")
    with pytest.raises(ValueError):
        TSPProblem.load(size=5, seed=0, encoding="lehmer", decoding="quantum")


def test_exact_vqe_on_the_hobo():
    """VQE(estimation="exact") on quantum miller94: the energy is <HOBO>,
    the mean tour cost under the ansatz, as with sampling (many shots)."""
    from quantum_or_lib.algorithms import VQE
    from quantum_or_lib.algorithms.optimizers.fixed_parameters import FixedParameters
    from quantum_or_lib.algorithms.optimizers.gradients.parameter_shift import ParameterShift
    from quantum_or_lib.core.output import OutputLevel

    q = TSPProblem.load(size=5, seed=0, encoding="miller94:quantum")
    theta = np.random.default_rng(3).uniform(0, np.pi, len(q.get_initial_params(1)))
    energies = {}
    for estimation in ("exact", "sampling"):
        algo = VQE(q, NumpyFastRunner(), FixedParameters(ParameterShift()), estimation=estimation)
        res = algo.run(p=1, max_eval=1, num_shots=20_000, initial_params=theta, output_level=OutputLevel.SILENT)
        energies[estimation] = algo.evaluate(theta).cost
        assert q.decode(res.final_best_bitstring) is not None
    assert energies["sampling"] == pytest.approx(energies["exact"], rel=0.01)
