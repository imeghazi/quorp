"""
tsp_problem/encodings/_miller_numba.py

Miller decoding compiled with numba (optional: `uv sync --extra fast`):
MillerEncoding.decode on every row of a bit array, as a loop compiled to
machine code. About 20-40x faster than decode per bitstring and 7-15x
faster than the numpy-vectorized decode_batch, whose gathers and scatters
on a few small integers per sample cost ~10 ns per element.

Same steps as miller._Step.apply, from the same precomputed tables
(miller._compiled_plan), so the same tours; tests/test_batch_decode.py
checks it against decode.
"""

from functools import lru_cache

import numpy as np

try:
    import numba
except ImportError:  # optional dependency
    numba = None

AVAILABLE = numba is not None


@lru_cache(maxsize=None)
def tables(N: int) -> tuple:
    """
    The plan for N cities as arrays: base size, then per step k, n, the bit
    slices (padded), i1_of (-1: no i_1), the z offsets and the recipes as
    gather indices into E = [c_0..c_{k-1}, z_0..z_k].
    """
    from quantum_or_problems.problems.travelling_salesman.encodings.miller import _compiled_plan

    _, base_n, steps = _compiled_plan(N)
    S = len(steps)
    K = max((s.k for s in steps), default=1)
    L = max((len(s.i1_of) for s in steps), default=1)
    ks = np.array([s.k for s in steps], dtype=np.int64)
    ns = np.array([s.n for s in steps], dtype=np.int64)
    slices = np.zeros((S, K, 2), dtype=np.int64)
    i1_lut = np.full((S, L), -1, dtype=np.int64)
    z_offset = np.zeros((S, K + 1), dtype=np.int64)
    recipe = np.zeros((S, K + 1, K), dtype=np.int64)
    for i, s in enumerate(steps):
        slices[i, : len(s.slices)] = s.slices
        i1_lut[i, : len(s.i1_of)] = [-1 if v is None else v for v in s.i1_of]
        z_offset[i, : s.k + 1] = [0] + [s.M0 - s.M[t] for t in range(1, s.k + 1)]
        for i_1, rec in s.recipes.items():
            recipe[i, i_1, : s.k] = [arg if kind == "s" else s.k + arg for kind, arg in rec]
    return base_n, ks, ns, slices, i1_lut, z_offset, recipe


def _decode_all(bits, N, base_n, ks, ns, slices, i1_lut, z_offset, recipe, out):
    """
    out[b] = Miller tour (1-indexed) of bits[b]. Returns -1 (no i_1 for a
    large value: decode raises StopIteration) or 0.
    """
    B = bits.shape[0]
    K = slices.shape[1]
    tour = np.empty(N, np.int64)
    nxt = np.empty(N, np.int64)
    c = np.empty(K, np.int64)
    e = np.empty(2 * K + 1, np.int64)
    f = np.empty(K, np.int64)
    alpha = np.empty(N + 1, np.int64)
    seen = np.zeros(N + 1, np.bool_)
    in_f = np.zeros(N + 1, np.bool_)
    for b in range(B):
        if base_n == 2:
            if bits[b, 0] == 0:
                tour[0], tour[1] = 1, 2
            else:
                tour[0], tour[1] = 2, 1
        else:  # miller._BASE3
            v = bits[b, 0] * 2 + bits[b, 1]
            if v == 0:
                tour[0], tour[1], tour[2] = 1, 2, 3
            elif v == 1:
                tour[0], tour[1], tour[2] = 2, 1, 3
            elif v == 2:
                tour[0], tour[1], tour[2] = 3, 2, 1
            else:
                tour[0], tour[1], tour[2] = 2, 3, 1
        n = base_n
        for s in range(ks.shape[0]):
            k = ks[s]
            n_new = ns[s]
            for j in range(k):
                x = 0
                for t in range(slices[s, j, 0], slices[s, j, 1]):
                    x = 2 * x + bits[b, t]
                c[j] = x + 1
            large = c[k - 1]
            i_1 = i1_lut[s, large]
            if i_1 < 0:
                return -1
            for j in range(k):
                e[j] = c[j]
            for j in range(k + 1):
                e[k + j] = large + z_offset[s, j]
            # Keep the first occurrence of each value <= n_new; fill the
            # other slots, in order, with the smallest cities not kept.
            for v in range(n_new + 1):
                seen[v] = False
                in_f[v] = False
            for j in range(k):
                val = e[recipe[s, i_1, j]]
                if val <= n_new and not seen[val]:
                    f[j] = val
                    seen[val] = True
                else:
                    f[j] = -1
            cand = 1
            for j in range(k):
                if f[j] == -1:
                    while seen[cand]:
                        cand += 1
                    f[j] = cand
                    cand += 1
            # alpha: identity, alpha[1..k] = f, chains closed.
            for v in range(n_new + 1):
                alpha[v] = v
            for j in range(k):
                alpha[j + 1] = f[j]
                in_f[f[j]] = True
            for init in range(1, k + 1):
                if in_f[init]:
                    continue
                cur = init
                while cur <= k:
                    cur = alpha[cur]
                alpha[cur] = init
            for j in range(n):
                nxt[j] = alpha[tour[j] + k]
            for j in range(k):
                nxt[n + j] = alpha[j + 1]
            n = n_new
            for j in range(n):
                tour[j] = nxt[j]
        for j in range(N):
            out[b, j] = tour[j]
    return 0


if AVAILABLE:
    _decode_all = numba.njit(cache=False, nogil=True)(_decode_all)


def decode(bits: np.ndarray, N: int) -> np.ndarray:
    """(B, num_qubits) uint8 bits -> (B, N) int64 0-indexed tours."""
    bits = np.ascontiguousarray(bits, dtype=np.uint8)
    out = np.empty((bits.shape[0], N), dtype=np.int64)
    if _decode_all(bits, N, *tables(N), out) < 0:
        raise StopIteration  # as _Step.apply: no t qualifies
    out -= 1
    return out
