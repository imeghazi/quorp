"""
tsp_problem/encodings/truncated_group.py

Truncated group-code encoding for TSP.
Encodes only a coset representative of `_col` in Sym(n) — a subset of the
n! permutations — using chunk widths auto-derived from the group's
neighbor structure. No transversal or disk cache is needed since sympy's
coset_unrank computes the representative directly.
"""

import math

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz
from sympy.combinatorics import Permutation, PermutationGroup

from ._base import TSPEncoding


# ---------------------------------------------------------------------------
# Format discovery — chunk widths and offsets derived from the group itself
# ---------------------------------------------------------------------------

def neib(group, ind):
    """Ranks of group elements that differ from element `ind` on exactly
    2 positions. Generates the n(n-1)/2 candidate transpositions of the
    base permutation's array_form and keeps those that are group members.
    O(n^2) candidates, no O(|G|) lookup map."""
    if group is None:
        return []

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


def _multiplicative_partitions(v, min_factor=2):
    """All non-decreasing tuples of factors >= 2 whose product is v."""
    if v == 1:
        yield ()
        return
    for f in range(min_factor, math.isqrt(v) + 1):
        if v % f == 0:
            for rest in _multiplicative_partitions(v // f, f):
                yield (f,) + rest
    yield (v,)


def _best_ordering(pieces):
    """Order blocks within a ratio: highest per-block waste first,
    exact (power-of-two) blocks last.
    Examples: {3,2} -> [3,2], {5,2} -> [5,2], {4,3} -> [3,4]."""
    return sorted(
        pieces,
        key=lambda p: (1 << ((p - 1).bit_length())) - p,
        reverse=True,
    )


def _best_split(v):
    """Ordered factorization of v (> 1) minimizing (total_bits, per-block
    wastes sorted descending, #pieces).

    'Lose the fewest words per block': total unused words in the joint
    bucket is factorization-invariant, so the real objective is to shrink
    the worst individual block's waste, then the next worst, etc."""
    if v <= 1:
        return [v]
    candidates = []
    for fac in _multiplicative_partitions(v):
        pieces = _best_ordering(fac)
        bits = sum((p - 1).bit_length() for p in pieces)
        deltas = sorted(
            ((1 << ((p - 1).bit_length())) - p for p in pieces),
            reverse=True,
        )
        candidates.append(((bits, tuple(deltas), len(pieces)), pieces))
    _, best_pieces = min(candidates, key=lambda item: item[0])
    return best_pieces


def generate_ranking_format(group, neighbors):
    """Chunk widths + per-chunk truncated-word counts from the division
    chain induced by the neighbor ranks: first value |G| // neighbors[0],
    then the ratios neighbors[i] // neighbors[i+1], each optimally split."""
    n_line = group.order()
    fmt, truncated_size = [], []
    if not neighbors:
        return fmt, truncated_size

    denom = neighbors[0]
    first_val = n_line // denom if denom > 0 else 0
    values = _best_split(first_val)

    for i in range(len(neighbors) - 1):
        a, b = neighbors[i], neighbors[i + 1]
        if b <= 0:
            continue
        assert a % b == 0, f"non-exact division {a}//{b} — chain would be distorted"
        values.extend(_best_split(a // b))

    for v in values:
        if v <= 1:
            bits, trunc = 0, 0
        else:
            bits = (v - 1).bit_length()
            trunc = (1 << bits) - v
        fmt.append(bits)
        truncated_size.append(trunc)

    return fmt, truncated_size


# ---------------------------------------------------------------------------
# Generator construction — replaces the hard-coded generator tables
# ---------------------------------------------------------------------------

def make_col_generators(n: int) -> list[Permutation]:
    """Symmetry generators of a column of size n, in natural order:
    p0 = (1 2), then 4-block reversals starting at odd 1-indexed starts."""
    gens = []

    # p0 = (1 2)
    p = list(range(n))
    p[0], p[1] = 1, 0
    gens.append(Permutation(p))

    for start in range(1, n - 2, 2):
        q = list(range(n))
        lo = start - 1
        for k in range(4):
            q[lo + k] = lo + 3 - k
        gens.append(Permutation(q))

    return gens


def interleave_order(gens: list[Permutation]) -> list[Permutation]:
    """Reorder [p0, ..., pmax] as pmax, p0, pmax-1, p1, ..."""
    m = len(gens)
    ordered = []
    i, j = 0, m - 1
    take_max = True
    while len(ordered) < m:
        if take_max and j >= 0:
            ordered.append(gens[j])
            j -= 1
        elif i < m:
            ordered.append(gens[i])
            i += 1
        take_max = not take_max
    return ordered


def make_col_group(n: int) -> PermutationGroup:
    """Column group for size n, generators in the validated interleave order."""
    return PermutationGroup(interleave_order(make_col_generators(n)))


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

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
    `coset_unrank`. Chunk widths (_bit_format) and per-chunk truncated-word
    counts (_offsets) are derived at init from the group's neighbor chain
    with the minimal-waste block split — no hard-coded tables.
    """

    def __init__(self, n_cities):
        self.n_cities = n_cities

        self._col = make_col_group(n_cities)

        # Derive chunk widths and offsets from the group structure.
        neighbors = neib(self._col, 0)
        self._bit_format, self._offsets = generate_ranking_format(
            self._col, neighbors
        )

        assert math.prod(
            2**n - o for n, o in zip(self._bit_format, self._offsets)
        ) == self._col.order(), "derived encoding does not cover the group exactly"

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
