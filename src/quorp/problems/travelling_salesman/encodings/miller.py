"""
tsp_problem/encodings/miller.py

Miller et al. Encoding for TSP.
Uses a bounded-dilation mapping from an hypercube to a permutation graph
to guarantee that a 1-bit flip results in a strictly bounded number of
transpositions in the TSP path, smoothing the optimization landscape.

Known defects, kept unchanged so that existing results stay reproducible
(use "miller96" for the corrected construction, "miller94" for the 1994
paper's one-to-one, one-transposition-per-bit-flip map):
    - far from one-to-one: e.g. 32 bitstrings give 8 tours at 5 cities,
      2^15 give 768 at 9 (intervals [M_t, M_{t+1}) instead of the shift
      rule's (M_t, M_{t+1}]; repeated values filled with the smallest
      unused city instead of fresh letters);
    - the plan uses steps outside the paper's hypotheses (k > 2^p).
"""

import math
from functools import lru_cache

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz

from ..kernels import miller as kernel
from ._base import TSPEncoding


@lru_cache(maxsize=None)
def _plan(N: int) -> tuple[tuple, int]:
    """
    Dynamic programming over the recursive construction: the sequence of
    (k, p, r) steps reaching N cities with the most hypercube bits, and that
    number of bits. Depends only on N, so it is computed once per N.
    """
    dp = {2: (1, []), 3: (2, [])}

    for n_target in range(4, N + 1):
        best_bits = -1
        best_steps = []

        for n_prev in range(2, n_target):
            k = n_target - n_prev
            if k < 2:
                continue

            r = 1
            max_val = (n_prev + 1) / (1 + r / k)
            p = int(math.log2(max_val)) if max_val >= 2 else 1

            bits_added = k * p + r

            if n_prev in dp:
                prev_bits, prev_steps = dp[n_prev]
                total_bits = prev_bits + bits_added

                if total_bits > best_bits:
                    best_bits = total_bits
                    best_steps = prev_steps + [(k, p, r)]

        if best_bits > -1:
            dp[n_target] = (best_bits, best_steps)

    return tuple(dp[N][1]), dp[N][0]


class _Step:
    """
    Everything one step (k, p, r=1) of the construction needs that does not
    depend on the bitstring, precomputed once: the bit slices of the c values,
    the thresholds M(t) and, for every possible large value, the index i_1
    and the recipe building g.
    """

    __slots__ = ("k", "n", "start", "slices", "i1_of", "recipes", "M0", "M")

    def __init__(self, k: int, p: int, r: int, n_current: int, start: int):
        assert r == 1
        self.k, self.n, self.start = k, n_current, start
        slices, idx = [], 0
        for _ in range(k - r):
            slices.append((start + idx, start + idx + p))
            idx += p
        for _ in range(r):
            slices.append((start + idx, start + idx + p + 1))
            idx += p + 1
        self.slices = slices

        def M(t):
            return (2**p) + math.ceil(t * (2**p) / k)

        self.M = [M(t) for t in range(k + 1)]
        self.M0 = self.M[0]

        # i_1 as a function of the large value c[-1] in [1, 2^(p+1)].
        # None: no t qualifies (the original raised StopIteration).
        i1_of = [None] * ((2 ** (p + 1)) + 1)
        for large_val in range(1, (2 ** (p + 1)) + 1):
            if 1 <= large_val < M(1):
                i1_of[large_val] = 0
                continue
            for t in range(1, k):
                upper = M(t + 1) if t < k - 1 else (2 ** (p + 1)) + 1
                if M(t) <= large_val < upper:
                    i1_of[large_val] = t
                    break
        self.i1_of = i1_of

        # g[i] = c[j] ("s", j) or a value derived from large_val ("z", d).
        recipes = {}
        for i_1 in set(v for v in i1_of if v is not None):
            recipe = []
            for i in range(k):
                if i_1 == 0:
                    recipe.append(("s", i) if i < k - 1 else ("z", 0))
                elif i == i_1 - 1:
                    recipe.append(("z", i_1))
                elif i == k - 1:
                    recipe.append(("s", i_1 - 1))
                else:
                    recipe.append(("s", i))
            recipes[i_1] = recipe
        self.recipes = recipes

    def apply(self, bitstring: str, prev: list) -> list:
        """Tour on n cities (1-indexed) from the previous step's tour `prev`."""
        k, N = self.k, self.n
        c = [1 + int(bitstring[a:b], 2) for a, b in self.slices]
        large_val = c[-1]
        i_1 = self.i1_of[large_val]
        if i_1 is None:
            raise StopIteration
        g = [
            c[arg] if kind == "s"
            else (large_val if arg == 0 else large_val - self.M[arg] + self.M0)
            for kind, arg in self.recipes[i_1]
        ]

        # Keep the first occurrence of each value <= N, fill the others with
        # the smallest unused cities, in order.
        seen = set()
        f = []
        for val in g:
            if val not in seen and val <= N:
                f.append(val)
                seen.add(val)
            else:
                f.append(None)
        if None in f:
            available = iter(city for city in range(1, N + 1) if city not in seen)
            f = [val if val is not None else next(available) for val in f]

        # alpha: r <= k -> f[r-1]; r > k not in f -> r; r > k in f -> the
        # start of the chain that ends at r (cycles closed, a bijection).
        alpha = list(range(N + 1))
        for r in range(1, k + 1):
            alpha[r] = f[r - 1]
        in_f = set(f)
        for init in range(1, k + 1):
            if init in in_f:
                continue
            curr = init
            while curr <= k:
                curr = alpha[curr]
            alpha[curr] = init

        return [alpha[v + k] for v in prev] + [alpha[v] for v in range(1, k + 1)]


@lru_cache(maxsize=None)
def _compiled_plan(N: int) -> tuple[int, int, tuple]:
    """(bits, base size, steps as _Step objects in application order)."""
    steps, bits = _plan(N)
    base_n = N - sum(k for k, _, _ in steps)
    base_bits = 1 if base_n == 2 else 2
    compiled, start, n = [], base_bits, base_n
    for k, p, r in steps:
        n += k
        compiled.append(_Step(k, p, r, n, start))
        start += k * p + r
    assert start == bits
    return bits, base_n, tuple(compiled)


@lru_cache(maxsize=None)
def _kernel_tables(N: int) -> tuple:
    """The plan for N cities as the kernel's arrays (kernels/miller.tables)."""
    _, base_n, steps = _compiled_plan(N)
    return kernel.tables(base_n, steps)


_BASE3 = {
    "00": [1, 2, 3],
    "01": [2, 1, 3],
    "10": [3, 2, 1],
    "11": [2, 3, 1],
}


class MillerEncoding(TSPEncoding):
    """
    Miller et al. encoding.

    Maps a D-dimensional hypercube into a permutation space using the
    recursive suffix-and-base construction to guarantee O(1) dilation.

    The bitstring is [base bits | step 1 bits | step 2 bits | ...]: the base
    (2 or 3 cities) is decoded first, then each step adds k cities. The plan
    and every per-step constant are computed once per number of cities.
    """

    name = "miller"

    def num_qubits(self, n_cities: int) -> int:
        """
        Returns exactly the number of qubits the recursive Miller algorithm
        needs and is capable of decoding. No ghost qubits.
        """
        return _plan(n_cities)[1]

    def decode(self, bitstring: str, n_cities: int) -> list:
        """
        Decodes the bitstring into a TSP permutation using the Miller mapping.
        """
        expected_bits, base_n, steps = _compiled_plan(n_cities)

        if len(bitstring) != expected_bits:
            raise ValueError(
                f"L'encodage de Miller pour N={n_cities} attend exactement {expected_bits} bits, reçu {len(bitstring)}."
            )

        if base_n == 2:
            tour = [1, 2] if bitstring[:1] == "0" else [2, 1]
        else:
            tour = _BASE3.get(bitstring[:2], [1, 2, 3])
        for step in steps:
            tour = step.apply(bitstring, tour)

        # 0-indexed for the rest of the framework
        return [city - 1 for city in tour]

    def _decode_batch(self, bits, n_cities: int):
        """decode_batch's kernel: kernels/miller.py."""
        return kernel.decode(bits, n_cities, _kernel_tables(n_cities))

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        """
        Applies the standard Ry brickwork ansatz.
        """
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)

    def _plan_miller_steps(self, N: int):
        """(steps, bits) of the construction for N cities (cached)."""
        steps, bits = _plan(N)
        return list(steps), bits
