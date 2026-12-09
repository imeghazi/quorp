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
"""

import math
from functools import lru_cache

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz
from quantum_or_lib.core.circuit import QCircuit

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


@lru_cache(maxsize=None)
def _kernel_table(n: int) -> np.ndarray:
    return np.array(transpositions(n), dtype=np.int64).reshape(-1, 2)


class Miller94Encoding(TSPEncoding):
    """
    Miller et al. (1994) Theorem 6a encoding: one-to-one, every bit flip
    exchanges exactly two cities. See the module docstring.
    """

    name = "miller94"

    def num_qubits(self, n_cities: int) -> int:
        return num_bits(n_cities)

    def decode(self, bitstring: str, n_cities: int) -> list:
        """Tour (0-indexed) = the transpositions of the set bits, in bit order."""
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
        The bitstring decoding to `tour` (0-indexed), the inverse of decode.

        Raises:
            ValueError: `tour` is not in the image (2^k of the n! tours).
        """
        bits = _encode(tuple(int(c) for c in tour), tuple(range(n_cities)))
        if bits is None:
            raise ValueError(f"tour {list(tour)} is not reachable by miller94 for N={n_cities}")
        return bits

    def decoder_circuit(self, n_cities: int) -> QCircuit:
        """
        Reversible decoder U |pos = 0>|x> = |pos(x)>|x> (out of place).

        Qubits: register "pos" first, n_cities registers of
        w = ceil(log2 n) qubits (hobo.register_width), register c on
        [c*w, (c+1)*w) holding the position of city c in decode(x), most
        significant bit first; then register "x", the num_bits(n) encoding
        qubits, kept unchanged.

        Gates: X gates writing c into register c (identity tour), then for
        each bit b, in bit order, a SWAP of the registers of the two cities
        of transpositions(n)[b], controlled by x_b: w * num_bits(n) CSWAPs.
        Swapping two cities' positions is exactly the relabelling decode
        applies, so the registers end as the inverse of decode(x).
        """
        from ..hobo import register_width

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
        return kernel.decode(bits, n_cities, _kernel_table(n_cities))

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        return np.full(self.num_qubits(n_cities) * p, math.pi / 2)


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
