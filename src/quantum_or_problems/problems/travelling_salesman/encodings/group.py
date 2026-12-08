"""
tsp_problem/encodings/group.py

Group-code encoding of all n! tours, for any n >= 3.

Every permutation factors uniquely as gamma o sigma with gamma in the column
group G (make_col_group) and sigma the canonical representative of its coset
{gamma o sigma : gamma in G}. The bitstring is

    [ group digits | coset digits ]

    group digits:  rank of gamma in G (sympy coset_unrank over G's
                   stabilizer chain), blocks from generate_ranking_format —
                   the same layout as TruncatedGroupEncoding.
    coset digits:  index of sigma's coset, blocks from
                   generate_ranking_format_cosets; sigma from coset_unrank.

Decoding is polynomial in n: gamma from G's precomputed basic transversals
(GroupUnranker), sigma from the closed form of the column group's coset
walk (column_coset_unrank, equal to the generic sympy coset_unrank).
"""

from __future__ import annotations

import math

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz

from . import _numba_decode
from ._base import TSPEncoding
from ._permutation_groups import (
    GroupUnranker,
    column_coset_unrank,
    coset_chain,
    group_chain,
    make_col_group,
)
from ._ranking import RankingFormat, generate_ranking_format, generate_ranking_format_cosets


class GroupEncoding(TSPEncoding):
    """
    Group-code encoding for the TSP on n cities (any n >= 3).

    Qubits: group block widths (as TruncatedGroupEncoding) followed by the
    coset block widths. Bitstrings using a truncated word of a block decode
    as if that digit were 0 (still a valid tour).
    """

    name = "group"

    def __init__(self, n_cities: int):
        if n_cities < 3:
            raise ValueError(f"GroupEncoding needs at least 3 cities, got {n_cities}.")
        self.n_cities = n_cities
        self._col = make_col_group(n_cities)
        self._unrank_group = GroupUnranker(self._col)

        self._group_format = RankingFormat(
            *generate_ranking_format(group_chain(self._col), self._col.order())
        )
        chain, n_cosets = coset_chain(n_cities, self._col)
        self._coset_format = RankingFormat(*generate_ranking_format_cosets(chain, n_cosets))

        assert self._group_format.size == self._col.order(), "group digits do not cover G"
        assert self._coset_format.size == n_cosets, "coset digits do not cover Sym(n)/G"

    @classmethod
    def create(cls, n_cities: int):
        return cls(n_cities)

    @property
    def _bit_format(self) -> list[list[int]]:
        """[group block widths, coset block widths]."""
        return [self._group_format.fmt, self._coset_format.fmt]

    def num_qubits(self, n_cities: int) -> int:
        return self._group_format.num_bits + self._coset_format.num_bits

    def decode(self, bitstring: str, n_cities: int) -> list[int]:
        """
        Bitstring -> tour gamma o sigma (gamma in G, sigma canonical coset
        representative): tour[i] = gamma(sigma(i)).
        """
        split = self._group_format.num_bits
        gamma = self._unrank_group(self._group_format.rank(bitstring[:split]))
        sigma = column_coset_unrank(self.n_cities, self._coset_format.rank(bitstring[split:]))
        return [gamma[s] for s in sigma]

    supports_batch = True

    def decode_batch(self, bits, n_cities: int, xp=np):
        """
        decode() of every row of a (B, num_qubits) bit array at once, by a
        compiled loop over the rows (_numba_decode.group); None without numba.

        Raises:
            RuntimeError: invalid branch count in the coset walk (as decode).
        """
        bits = self._batch_input(bits, n_cities)
        if bits is None:
            return None
        nd = _numba_decode
        Lg = nd.n_limbs(self._group_format.size.bit_length())
        Lc = nd.n_limbs(self._coset_format.size.bit_length())
        out = np.empty((len(bits), self.n_cities), dtype=np.int64)
        status = nd.group(
            bits, self._group_format.num_bits,
            Lg, *nd.format_arrays(self._group_format), *nd.unranker_arrays(self._unrank_group),
            Lc, *nd.format_arrays(self._coset_format), *nd.coset_tables(self.n_cities, Lc),
            out,
        )
        if status < 0:
            raise RuntimeError("Invalid branch count")
        return out

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)
