"""
tsp_problem/encodings/truncated_group.py

Truncated group-code encoding for TSP.
Encodes only a coset representative of `_col` in Sym(n) — a subset of the
n! permutations — using the "line" chunk widths from GroupEncoding. No
transversal or disk cache is needed since sympy's coset_unrank computes
the representative directly.
"""

import math

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz
from sympy.combinatorics import Permutation, PermutationGroup

from ._base import TSPEncoding


def _build_repr(n_bits: int, offset: int) -> dict[str, int]:
    """
    Build a Gray-code rank dict for `n_bits` bits, skipping `offset` entries.
    Iterates directly without materializing the full code list.
    """
    result = {}
    rank = 0
    for i in range(offset, 2**n_bits):
        gray = i ^ (i >> 1)
        code = format(gray, f"0{n_bits}b")
        result[code] = rank
        rank += 1
    return result


class TruncatedGroupEncoding(TSPEncoding):
    """
    Truncated group-code encoding for the TSP on n cities.

    Encodes a coset representative of `_col` (a PermutationGroup of Sym(n))
    via a truncated Gray-code bitstring, decoded through sympy's
    `coset_unrank`. Unlike GroupEncoding, no row transversal is computed or
    cached — only a subset of the n! permutations is reachable, which is
    intended: this encoding is meant to be combined with a classical
    neighborhood search (e.g. 2-opt) between FVQE runs to cover the rest.
    """

    def __init__(self, n_cities):
        self.n_cities = n_cities

        if n_cities == 8:
            self._bit_format: list[int] = [1, 2, 2, 1, 3]
            self._offsets = [0, 0, 1, 0, 0]
            self._generators = [
                Permutation([3, 2, 1, 0, 4, 5, 6, 7]),  # (1 4)(2 3)
                Permutation([1, 0, 2, 3, 4, 5, 6, 7]),  # (1 2)
                Permutation([0, 1, 2, 3, 7, 6, 5, 4]),  # (5 8)(6 7)
                Permutation([0, 1, 2, 3, 5, 4, 6, 7]),  # (5 6)
                Permutation([0, 1, 5, 4, 3, 2, 6, 7]),  # (3 6)(4 5)
                Permutation([0, 1, 3, 2, 4, 5, 6, 7]),  # (3 4)
            ]
        elif n_cities == 16:
            self._bit_format: list[int] = [1, 2, 2, 1, 3, 3, 1, 2, 2, 3, 1, 4]
            self._offsets = [0, 0, 1, 0, 0, 3, 0, 1, 0, 1, 0, 0]
            self._generators = [
                Permutation(
                    [1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
                ),  # (0 1)
                Permutation(
                    [3, 2, 1, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
                ),  # (0 3)(1 2)
                Permutation(
                    [0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 12, 13, 14, 15]
                ),  # (4 7)(5 6)
                Permutation(
                    [0, 1, 5, 4, 3, 2, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
                ),  # (2 5)(3 4)
                Permutation(
                    [0, 1, 2, 3, 4, 5, 9, 8, 7, 6, 10, 11, 12, 13, 14, 15]
                ),  # (6 9)(7 8)
                Permutation(
                    [0, 1, 2, 3, 4, 5, 6, 7, 11, 10, 9, 8, 12, 13, 14, 15]
                ),  # (8 11)(9 10)
                Permutation(
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 12, 11, 10, 14, 15]
                ),  # (10 13)(11 12)
                Permutation(
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 14, 13, 12]
                ),  # (12 15)(13 14)
            ]
        else:
            raise TypeError(f"Encoding not defined for {n_cities} cities.")

        self._col = PermutationGroup(self._generators)
        self._repr = [
            _build_repr(n, off) for n, off in zip(self._bit_format, self._offsets)
        ]

        n_line = math.prod(2**n - o for n, o in zip(self._bit_format, self._offsets))
        weights: list[int] = []
        prod = 1
        for d in self._repr:
            prod *= len(d)
            weights.append(n_line // prod)
        self._weights = weights

    @property
    def name(self) -> str:
        return "truncated_group"

    def num_qubits(self, n_cities: int) -> int:
        return sum(self._bit_format)

    def decode(self, bitstring: str, n_cities: int) -> list[int]:
        """
        Convert a bitstring to a city-visit permutation via coset_unrank.
        """
        rank = 0
        pos = 0
        for i, width in enumerate(self._bit_format):
            rank += (
                self._repr[i].get(bitstring[pos : pos + width], 0) * self._weights[i]
            )
            pos += width

        return self._col.coset_unrank(rank).array_form

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)
