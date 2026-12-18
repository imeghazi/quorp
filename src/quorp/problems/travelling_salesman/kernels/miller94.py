"""
Miller94Encoding.decode of every row (see kernels/__init__.py): the
transpositions of the set bits, in bit order, applied to the identity.
"""

import numpy as np

from .._numba import jit


def decode(bits: np.ndarray, n_cities: int, pairs: np.ndarray) -> np.ndarray:
    """(B, k) uint8 bits -> (B, n_cities) int64 tours (0-indexed);
    pairs = miller94._kernel_table(n_cities), (k, 2)."""
    out = np.empty((len(bits), n_cities), dtype=np.int64)
    _rows(bits, pairs, out)
    return out


@jit
def _rows(bits, pairs, out):
    B, N = out.shape
    where = np.empty(N, np.int64)
    for b in range(B):
        for c in range(N):
            out[b, c] = c
            where[c] = c
        for t in range(pairs.shape[0]):
            if bits[b, t]:
                p, q = pairs[t, 0], pairs[t, 1]
                i, j = where[p], where[q]
                out[b, i], out[b, j] = q, p
                where[p], where[q] = j, i
