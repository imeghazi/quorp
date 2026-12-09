"""
tsp_problem/quantum_decoded.py

TSP with the miller94 decoding done in the circuit: the "full quantum"
version of the sampling VQA loop.

    |0>_pos |0>_x --ansatz on x--> sum_x psi(x) |0>_pos |x>
                  --Miller94 decoder--> sum_x psi(x) |pos(x)> |x>
                  --measure pos--> registers -> energy of the HOBO
                    Hamiltonian (hobo.py) = tour cost

Qubits: the binary position register first (n registers of
w = ceil(log2 n) qubits, register c = position of city c), the measured
decision qubits; then the D = num_bits(n) miller94 qubits, where the ansatz
acts (D * p parameters, as with classical decoding).

The outcome distribution, and so the mean energy, is the same as measuring
the miller94 qubits and decoding them classically: this costs n*w extra
qubits and w*D CSWAPs, and gives the circuit an explicit permutation
register and cost Hamiltonian. Simulation holds 2^D amplitudes (sparse
statevector): practical up to about 10 cities (D = 15).
That sparse statevector is in the lib's main branch (2eb0a80, merged from
cvrptw-grover), not in lib dev: with lib dev the statevector is dense
(2^(R + D) amplitudes), about 6 cities at most.
"""

import numpy as np
from quantum_or_lib.core.circuit import QCircuit

from .encodings.miller94 import Miller94Encoding
from .hobo import hobo_energies, hobo_pauli, hobo_terms, positions_to_tour, register_width
from .problem import TSPProblem


class QuantumDecodedTSP(TSPProblem):
    """TSPProblem measured on a binary position register (module docstring)."""

    def __init__(self, distance_matrix, encoding=None, name: str = "TSP", instance_id=None):
        encoding = encoding or Miller94Encoding()
        if not isinstance(encoding, Miller94Encoding):
            raise ValueError(
                f"quantum decoding is implemented for the miller94 encoding only, got {encoding.name!r}"
            )
        super().__init__(distance_matrix, encoding, name, instance_id)
        self.name = f"{self.name}-qdecode"
        self._terms = None

    @classmethod
    def from_problem(cls, problem: TSPProblem) -> "QuantumDecodedTSP":
        """The same instance (distances, id, known optimum), decoded in the circuit."""
        q = cls(problem.distance_matrix, problem.encoding, instance_id=problem.instance_id)
        q.known_optimum = problem.known_optimum
        return q

    # Qubit layout -------------------------------------------------------------------

    @property
    def register_qubits(self) -> int:
        """n * w: the position registers (qubits 0 .. n*w - 1)."""
        return self.n_cities * register_width(self.n_cities)

    @property
    def miller_qubits(self) -> int:
        """D: the miller94 qubits, after the registers."""
        return self.encoding.num_qubits(self.n_cities)

    @property
    def num_qubits(self) -> int:
        return self.register_qubits + self.miller_qubits

    @property
    def num_decision_qubits(self) -> int:
        return self.register_qubits

    # Circuit ------------------------------------------------------------------------

    def get_ansatz(self):
        """
        ansatz(qc, theta, n, p): the encoding's ansatz on the miller94
        qubits (n is ignored: the ansatz acts on D qubits only), then the
        decoder on every qubit.
        """
        R, D = self.register_qubits, self.miller_qubits
        decoder = self.encoding.decoder_circuit(self.n_cities)
        encoding_ansatz = self.encoding.ansatz

        def ansatz(qc, theta, n, p):
            sub = QCircuit(D, name="Miller94Ansatz")
            encoding_ansatz(sub, theta, D, p)
            qc.append(sub, list(range(R, R + D)))
            qc.append(decoder, list(range(R + D)))

        return ansatz

    # Cost: the HOBO Hamiltonian on the measured registers ---------------------------

    @property
    def hobo(self):
        """hobo.HoboTerms of the tour cost on the registers (built once)."""
        if self._terms is None:
            self._terms = hobo_terms(self.distance_matrix)
        return self._terms

    def get_hamiltonian(self) -> list:
        """The HOBO as (coef, pauli_str) over all R + D qubits (identity on x)."""
        return hobo_pauli(self.distance_matrix, num_qubits=self.num_qubits)

    def costs_from_bits(self, bits: np.ndarray) -> np.ndarray:
        """HOBO energy of each measured register row (= tour cost)."""
        bits = np.ascontiguousarray(bits, dtype=np.uint8)
        if len(bits) == 0:
            return np.zeros(0)
        return hobo_energies(self.hobo, bits[:, : self.register_qubits])

    def costs(self, bitstrings: list[str]) -> np.ndarray:
        if not bitstrings:
            return np.zeros(0)
        return self.costs_from_bits(_bits(bitstrings))

    def decode(self, bitstring: str) -> list | None:
        """Tour read from the measured position registers (None if not a permutation)."""
        tours = positions_to_tour(_bits([bitstring[: self.register_qubits]]), self.n_cities)
        return None if tours is None else [int(c) for c in tours[0]]


def _bits(bitstrings) -> np.ndarray:
    return np.frombuffer("".join(bitstrings).encode("ascii"), dtype=np.uint8).reshape(len(bitstrings), -1) - ord("0")
