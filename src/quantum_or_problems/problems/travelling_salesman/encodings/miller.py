"""
tsp_problem/encodings/miller.py

Miller et al. Encoding for TSP.
Uses a bounded-dilation mapping from an hypercube to a permutation graph
to guarantee that a 1-bit flip results in a strictly bounded number of
transpositions in the TSP path, smoothing the optimization landscape.
"""

import math
from functools import lru_cache

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz

from . import _miller_numba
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


class _BatchStep:
    """
    A _Step as arrays, for decoding many bitstrings at once (decode_batch):
    i1_of as a lookup table (-1: no i_1) and the recipes as gather indices
    into E = [c_0..c_{k-1}, z_0..z_k] with z_0 = large value,
    z_t = large - M[t] + M[0]. The c values of every step are computed
    together by _batch_plan's weight matrix (columns cols of it).
    """

    def __init__(self, step: _Step, cols: slice):
        k = step.k
        self.k, self.n, self.cols = k, step.n, cols
        self.i1_lut = np.array([-1 if v is None else v for v in step.i1_of], dtype=np.int64)
        self.z_offset = np.array([0] + [step.M0 - step.M[t] for t in range(1, k + 1)], dtype=np.int64)
        recipe = np.zeros((k + 1, k), dtype=np.int64)  # row i_1 (some unused)
        for i_1, rec in step.recipes.items():
            recipe[i_1] = [arg if kind == "s" else k + arg for kind, arg in rec]
        self.recipe = recipe
        self.tri = np.tril(np.ones((k, k), dtype=bool), -1)  # j < i
        # The m-th smallest city not kept is <= k + m <= 2k (at most k kept).
        self.n_small = min(2 * k, step.n)

    def apply(self, c, prev, xp):
        """(B, n_prev) tours (1-indexed) -> (B, n) tours, as _Step.apply per row."""
        k, N, K2 = self.k, self.n, self.n_small
        B = c.shape[0]
        large = c[:, -1]
        i_1 = xp.asarray(self.i1_lut)[large]
        if bool((i_1 < 0).any()):
            raise StopIteration  # as _Step.apply: no t qualifies
        e = xp.concatenate([c, large[:, None] + xp.asarray(self.z_offset)[None, :]], axis=1)
        g = xp.take_along_axis(e, xp.asarray(self.recipe)[i_1], axis=1)  # (B, k)

        # Keep the first occurrence of each value <= N; fill the other slots,
        # in order, with the smallest cities not kept (all <= 2k).
        eq = (g[:, :, None] == g[:, None, :]) & xp.asarray(self.tri)[None]
        keep = (g <= N) & ~eq.any(axis=2)
        rows = xp.arange(B)[:, None]
        seen = xp.zeros((B, K2 + 1), dtype=bool)  # column 0: sink for the others
        seen[xp.broadcast_to(rows, g.shape), xp.where(keep & (g <= K2), g, 0)] = True
        seen = seen[:, 1:]
        free = xp.argsort(seen, axis=1, kind="stable") + 1  # (B, 2k): not kept first, ascending
        slot = xp.cumsum(~keep, axis=1) - 1
        f = xp.where(keep, g, xp.take_along_axis(free, xp.clip(slot, 0, K2 - 1), axis=1))

        # alpha = identity, alpha[1..k] = f; each chain init -> ... -> end > k
        # started at an init in 1..k not in f closes with alpha[end] = init.
        # The walk only reads alpha[1..k] (= f), so it runs on f alone.
        a_small = xp.concatenate([xp.zeros((B, 1), dtype=f.dtype), f], axis=1)  # index 0..k
        init = xp.broadcast_to(xp.arange(1, k + 1), (B, k))
        cur = init
        for _ in range(k):
            inside = cur <= k
            if not bool(inside.any()):
                break
            cur = xp.where(inside, xp.take_along_axis(a_small, xp.where(inside, cur, 0), axis=1), cur)
        in_f = (f[:, :, None] == init[:, None, :]).any(axis=1)  # (B, k): init j+1 in f
        start = ~in_f

        # New tour = [alpha(v + k) for v in prev] + alpha[1..k]: v + k > k, so
        # alpha is the identity there except at the chain ends.
        head = prev + k
        n_prev = prev.shape[1]
        pos = xp.empty((B, n_prev + 1), dtype=prev.dtype)  # pos[b, v]: index of v in prev[b]
        pos[xp.broadcast_to(rows, prev.shape), prev] = xp.arange(n_prev)
        b_idx = xp.broadcast_to(rows, cur.shape)[start]
        head[b_idx, pos[b_idx, cur[start] - k]] = init[start]
        return xp.concatenate([head, f], axis=1)


@lru_cache(maxsize=None)
def _batch_plan(N: int) -> tuple:
    """
    (bits, base size, weight matrix W, steps as _BatchStep): bits @ W + 1
    gives the c values of every step side by side.
    """
    bits, base_n, steps = _compiled_plan(N)
    slices = [sl for st in steps for sl in st.slices]
    W = np.zeros((bits, len(slices)), dtype=np.float32)
    for j, (a, b) in enumerate(slices):
        W[a:b, j] = 2.0 ** np.arange(b - a - 1, -1, -1)
    batch, col = [], 0
    for st in steps:
        batch.append(_BatchStep(st, slice(col, col + len(st.slices))))
        col += len(st.slices)
    return bits, base_n, W, tuple(batch)


# _BASE3 as a table indexed by the first two bits (b0 * 2 + b1).
_BASE3_TABLE = np.array([[1, 2, 3], [2, 1, 3], [3, 2, 1], [2, 3, 1]], dtype=np.int64)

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

    supports_batch = True

    #: Use the numba kernel (_miller_numba) when numba is installed and the
    #: arrays are numpy ones; False forces the array version (tests).
    use_numba: bool = True

    def decode_batch(self, bits, n_cities: int, xp=np):
        """
        decode() of every row of a (B, num_qubits) bit array at once (see
        TSPEncoding.decode_batch). Returns a (B, n_cities) int64 array of
        0-indexed tours.

        With numba (extra "fast") and numpy arrays: a compiled loop over
        the rows (~0.5-1 us per sample). Otherwise the same steps as array
        operations over the rows (any array namespace xp, e.g. cupy; ~3x
        faster than decode per bitstring on a CPU).
        """
        expected_bits = _plan(n_cities)[1]
        if bits.ndim != 2 or bits.shape[1] != expected_bits:
            raise ValueError(
                f"Miller for N={n_cities} expects (B, {expected_bits}) bits, got {tuple(bits.shape)}."
            )
        if xp is np and self.use_numba and _miller_numba.AVAILABLE:
            return _miller_numba.decode(bits, n_cities)
        return self._decode_batch_array(bits, n_cities, xp)

    def _decode_batch_array(self, bits, n_cities: int, xp=np):
        """decode_batch as array operations over the rows (no numba)."""
        _, base_n, W, steps = _batch_plan(n_cities)
        B = bits.shape[0]
        if base_n == 2:
            first = bits[:, 0].astype(xp.int64)
            tour = xp.stack([1 + first, 2 - first], axis=1)
        else:
            idx = bits[:, 0].astype(xp.int64) * 2 + bits[:, 1].astype(xp.int64)
            tour = xp.asarray(_BASE3_TABLE)[idx]
        tour = tour.reshape(B, base_n)
        # Slice values are < 2^(p+1) (small integers), exact in float32: one BLAS product.
        c_all = (bits.astype(xp.float32) @ xp.asarray(W)).astype(xp.int64) + 1
        for step in steps:
            tour = step.apply(c_all[:, step.cols], tour, xp)
        return tour - 1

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
