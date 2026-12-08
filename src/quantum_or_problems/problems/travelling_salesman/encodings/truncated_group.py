"""
tsp_problem/encodings/truncated_group.py

Truncated group-code encoding for TSP.
Encodes only the elements of the column group G = make_col_group(n), a
subgroup of Sym(n) of order 2^m m! (m = n // 2), using block widths derived
from the group's neighbor structure. GroupEncoding uses the same group
digits and adds the coset digits to reach every tour.
"""

from __future__ import annotations

import math

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz

from . import _numba_decode
from ._base import TSPEncoding
from ._permutation_groups import (  # noqa: F401  (make_col_* re-exported)
    GroupUnranker,
    combinatorics,
    interleave_order,
    make_col_generators,
    make_col_group,
)
from ._ranking import RankingFormat, generate_ranking_format


def neib(group, ind):
    """Ranks of group elements that differ from element `ind` on exactly
    2 positions. Generates the n(n-1)/2 candidate transpositions of the
    base permutation's array_form and keeps those that are group members.
    O(n^2) candidates, no O(|G|) lookup map."""
    if group is None:
        return []

    Permutation = combinatorics().Permutation
    base = list(group.coset_unrank(ind).array_form)
    n = len(base)
    neighbors = set()
    for a in range(n):
        for b in range(a + 1, n):
            cand = base.copy()
            cand[a], cand[b] = cand[b], cand[a]
            candidate = Permutation(cand)
            if candidate in group:
                neighbors.add(group.coset_rank(candidate))

    return sorted(neighbors, reverse=True)


class TruncatedGroupEncoding(TSPEncoding):
    """
    Truncated group-code encoding for the TSP on n cities.

    Encodes an element of `_col` (a PermutationGroup of Sym(n)) via a
    truncated Gray-code bitstring, decoded through sympy's `coset_unrank`
    (rank within the group). Block widths (_bit_format) and per-block
    truncated-word counts (_offsets) are derived at init from the group's
    neighbor chain with the minimal-waste block split — no hard-coded tables.
    """

    def __init__(self, n_cities):
        self.n_cities = n_cities

        self._col = make_col_group(n_cities)
        self._unrank = GroupUnranker(self._col)

        # Derive block widths and offsets from the group structure.
        neighbors = neib(self._col, 0)
        self._format = RankingFormat(
            *generate_ranking_format(neighbors, self._col.order())
        )
        self._bit_format, self._offsets = self._format.fmt, self._format.offsets

        assert self._format.size == self._col.order(), (
            "derived encoding does not cover the group exactly"
        )

    name = "truncated_group"

    @classmethod
    def create(cls, n_cities: int):
        return cls(n_cities)

    def num_qubits(self, n_cities: int) -> int:
        return sum(self._bit_format)

    def decode(self, bitstring: str, n_cities: int) -> list[int]:
        """
        Convert a bitstring to a city-visit permutation (an element of G).
        """
        rank = self._format.rank(bitstring)
        return self._unrank(rank)

    supports_batch = True

    def decode_batch(self, bits, n_cities: int, xp=np):
        """
        decode() of every row of a (B, num_qubits) bit array at once, by a
        compiled loop over the rows (_numba_decode.truncated_group); None without numba.
        """
        bits = self._batch_input(bits, n_cities)
        if bits is None:
            return None
        L = _numba_decode.n_limbs(self._format.size.bit_length())
        out = np.empty((len(bits), self.n_cities), dtype=np.int64)
        _numba_decode.truncated_group(
            bits, L, *_numba_decode.format_arrays(self._format),
            *_numba_decode.unranker_arrays(self._unrank), out,
        )
        return out

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)
