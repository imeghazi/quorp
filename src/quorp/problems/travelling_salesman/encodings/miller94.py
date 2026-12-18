"""
tsp_problem/encodings/miller94.py

Miller, Pritikin & Sudborough (1994), "Near embeddings of hypercubes into
Cayley graphs on the symmetric group", IEEE Trans. Computers 43(1),
Theorem 6a (with Lemma 1): a one-to-one map Q(k_n) -> S_n of dilation 1 in
the transposition graph TransS(n).

Construction (Lemma 1, split n = n1 + n2 with n1 = n // 2 <= n2): the tour
of the first n1 cities a_1..a_n1 from its k_n1 bits, followed by the tour of
the last n2 cities A_1..A_n2 from its k_n2 bits; then, for each of the n1
remaining bits set, the cities a_i and A_i exchange places. So

    k_1 = 0,   k_n = k_{n//2} + k_{ceil(n/2)} + n//2   (about n log2(n) / 2)

Unrolled, the tour is a product of fixed transpositions, one per bit:

    tour(x) = T_1^{x_1} T_2^{x_2} ... T_k^{x_k} (identity),

T_b exchanging two fixed cities (relabelling, applied in bit order). Hence:
    - one-to-one: 2^k distinct tours;
    - flipping any one bit exchanges exactly two cities of the tour (which
      two depends on the other bits);
    - as a quantum circuit, each qubit controls one fixed SWAP of two city
      registers (tour stored as each city's position).

Two decoding modes (TSPEncoding.from_name("miller94", n, decoding=...)):

    classical (default): the D = num_bits(n) qubits are measured and
        decoded by decode() (or the numba kernel).
    quantum: the decoding is done in the circuit,

        |0>_pos |0>_x --ansatz on x--> sum_x psi(x) |0>_pos |x>
                      --decoder_circuit--> sum_x psi(x) |pos(x)> |x>
                      --measure pos--> registers -> tour

        Qubits: the binary position register first (n registers of
        w = ceil(log2 n) qubits, register c = position of city c), the
        measured qubits; then the D miller94 qubits, where the ansatz acts
        (D * p parameters, as classically). The cost Hamiltonian is the HOBO
        of _position_register.py (equal to the tour cost on these registers).

        The outcome distribution, and so the mean energy, is the same as
        with classical decoding: this costs n*w extra qubits and w*D CSWAPs,
        and gives the circuit an explicit permutation register and cost
        Hamiltonian. Simulation holds 2^D amplitudes (sparse statevector, in
        the lib's main branch): practical up to about 10 cities (D = 15).
        With a dense statevector (2^(n*w + D) amplitudes), about 6 cities.
"""

import math
from functools import lru_cache

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz
from quantum_or_lib.core.circuit import QCircuit

from ._position_register import hobo_pauli, positions_to_tour, register_width
from ..kernels import miller94 as kernel
from ._base import TSPEncoding


@lru_cache(maxsize=None)
def num_bits(n: int) -> int:
    """k_n of Theorem 6: k_1 = 0, k_n = k_{n//2} + k_{ceil(n/2)} + n//2."""
    if n <= 1:
        return 0
    return num_bits(n // 2) + num_bits(n - n // 2) + n // 2


@lru_cache(maxsize=None)
def transpositions(n: int) -> tuple[tuple[int, int], ...]:
    """
    The pair of cities (0-indexed) that bit b exchanges, for every bit b in
    bitstring order: the first half's bits, the second half's, then the
    exchanges a_i <-> A_i of this level.
    """

    def rec(cities: tuple) -> list:
        m = len(cities)
        if m <= 1:
            return []
        a, A = cities[: m // 2], cities[m // 2:]
        return rec(a) + rec(A) + [(a[i], A[i]) for i in range(m // 2)]

    pairs = tuple(rec(tuple(range(n))))
    assert len(pairs) == num_bits(n)
    return pairs


def register_qubits(n: int) -> int:
    """n * w: the position registers of quantum decoding."""
    return n * register_width(n)


@lru_cache(maxsize=None)
def _cities_of_quantum_width(num_qubits: int) -> int:
    """n with register_qubits(n) + num_bits(n) == num_qubits (strictly increasing in n)."""
    n = 1
    while register_qubits(n) + num_bits(n) < num_qubits:
        n += 1
    if register_qubits(n) + num_bits(n) != num_qubits:
        raise ValueError(f"no number of cities uses {num_qubits} qubits with quantum miller94 decoding")
    return n


@lru_cache(maxsize=None)
def _kernel_table(n: int) -> np.ndarray:
    return np.array(transpositions(n), dtype=np.int64).reshape(-1, 2)


class Miller94Encoding(TSPEncoding):
    """
    Miller et al. (1994) Theorem 6a encoding: one-to-one, every bit flip
    exchanges exactly two cities. Decoded classically or in the circuit
    (decoding = "quantum"). See the module docstring.
    """

    name = "miller94"
    decodings = ("classical", "quantum")

    @property
    def quantum(self) -> bool:
        return self.decoding == "quantum"

    def num_qubits(self, n_cities: int) -> int:
        """D = num_bits(n); quantum decoding: n*w position qubits + D."""
        if self.quantum:
            return register_qubits(n_cities) + num_bits(n_cities)
        return num_bits(n_cities)

    def num_measured_qubits(self, n_cities: int) -> int:
        """D; quantum decoding: the n*w position qubits only."""
        return register_qubits(n_cities) if self.quantum else num_bits(n_cities)

    def decode(self, bitstring: str, n_cities: int) -> list | None:
        """
        Tour (0-indexed) = the transpositions of the set bits, in bit order.
        Quantum decoding: the tour read from the measured position registers
        (the first n*w characters), None if they are not a permutation.
        """
        if self.quantum:
            R = register_qubits(n_cities)
            if len(bitstring) < R:
                raise ValueError(f"miller94 (quantum) for N={n_cities} expects {R} bits, got {len(bitstring)}.")
            bits = np.frombuffer(bitstring[:R].encode("ascii"), dtype=np.uint8)[None, :] - ord("0")
            tours = positions_to_tour(bits, n_cities)
            return None if tours is None else [int(c) for c in tours[0]]
        return self._decode_classical(bitstring, n_cities)

    def _decode_classical(self, bitstring: str, n_cities: int) -> list:
        pairs = transpositions(n_cities)
        if len(bitstring) != len(pairs):
            raise ValueError(
                f"miller94 for N={n_cities} expects {len(pairs)} bits, got {len(bitstring)}."
            )
        tour = list(range(n_cities))
        where = list(range(n_cities))  # where[city] = its position in tour
        for bit, (p, q) in zip(bitstring, pairs):
            if bit == "1":
                i, j = where[p], where[q]
                tour[i], tour[j] = q, p
                where[p], where[q] = j, i
        return tour

    def encode(self, tour, n_cities: int) -> str:
        """
        The bitstring decoding to `tour` (0-indexed), the inverse of decode:
        the miller94 bits; quantum decoding: the measured position registers
        (position of each city, w bits, most significant first).

        Raises:
            ValueError: `tour` is not in the image (2^k of the n! tours).
        """
        bits = _encode(tuple(int(c) for c in tour), tuple(range(n_cities)))
        if bits is None:
            raise ValueError(f"tour {list(tour)} is not reachable by miller94 for N={n_cities}")
        if self.quantum:
            w = register_width(n_cities)
            position = {int(c): p for p, c in enumerate(tour)}
            return "".join(format(position[c], f"0{w}b") for c in range(n_cities))
        return bits

    def decoder_circuit(self, n_cities: int) -> QCircuit:
        """
        Reversible decoder U |pos = 0>|x> = |pos(x)>|x> (out of place).

        Qubits: register "pos" first, n_cities registers of
        w = ceil(log2 n) qubits (_position_register.register_width), register c on
        [c*w, (c+1)*w) holding the position of city c in decode(x), most
        significant bit first; then register "x", the num_bits(n) encoding
        qubits, kept unchanged.

        Gates: X gates writing c into register c (identity tour), then for
        each bit b, in bit order, a SWAP of the registers of the two cities
        of transpositions(n)[b], controlled by x_b: w * num_bits(n) CSWAPs.
        Swapping two cities' positions is exactly the relabelling decode
        applies, so the registers end as the inverse of decode(x).
        """
        w = register_width(n_cities)
        qc = QCircuit(name=f"Miller94Decoder-{n_cities}")
        pos = qc.add_register("pos", n_cities * w)
        x = qc.add_register("x", num_bits(n_cities))
        for c in range(n_cities):
            for j in range(w):
                if (c >> (w - 1 - j)) & 1:
                    qc.x(pos[c * w + j])
        for b, (p, q) in enumerate(transpositions(n_cities)):
            for j in range(w):
                qc.cswap(x[b], pos[p * w + j], pos[q * w + j])
        return qc

    def _decode_batch(self, bits, n_cities: int):
        if self.quantum:
            # None (row-by-row decode) when a row is not a permutation
            return positions_to_tour(bits, n_cities)
        return kernel.decode(bits, n_cities, _kernel_table(n_cities))

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        """
        RY brickwork on the num_qubits qubits. Quantum decoding: the
        brickwork on the D miller94 qubits (after the registers), then
        decoder_circuit on every qubit.
        """
        if not self.quantum:
            ry_brickwork_ansatz(qc, theta, num_qubits, p)
            return
        n = _cities_of_quantum_width(num_qubits)
        R, D = register_qubits(n), num_bits(n)
        sub = QCircuit(D, name="Miller94Ansatz")
        ry_brickwork_ansatz(sub, theta, D, p)
        qc.append(sub, list(range(R, R + D)))
        qc.append(self.decoder_circuit(n), list(range(R + D)))

    def cost_hamiltonian(self, distance_matrix, num_qubits: int) -> list | None:
        """Quantum decoding: the HOBO of _position_register.py on the position registers
        (identity on the miller94 qubits). Classical: None."""
        if not self.quantum:
            return None
        return hobo_pauli(distance_matrix, num_qubits=num_qubits)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        """pi/2 for each of the D * p parameters (both decodings)."""
        return np.full(num_bits(n_cities) * p, math.pi / 2)


def _encode(tour: tuple, cities: tuple):
    """
    Bits of `tour` (a string over `cities`) in Lemma 1's layout, or None.
    Top level: a_i is in the second half iff its exchange bit is set; undo
    the exchanges and recurse on both halves.
    """
    m = len(cities)
    if m <= 1:
        return "" if tour == cities else None
    a, A = cities[: m // 2], cities[m // 2:]
    second = set(tour[m // 2:])
    top = ["1" if a_i in second else "0" for a_i in a]
    swap = {}
    for a_i, A_i, b in zip(a, A, top):
        if b == "1":
            swap[a_i], swap[A_i] = A_i, a_i
    untangled = tuple(swap.get(c, c) for c in tour)
    left, right = _encode(untangled[: m // 2], a), _encode(untangled[m // 2:], A)
    if left is None or right is None:
        return None
    return left + right + "".join(top)
