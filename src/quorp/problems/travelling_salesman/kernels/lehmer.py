"""LehmerEncoding.decode of every row (see kernels/__init__.py)."""

import numpy as np

from .._numba import jit
from . import _bigint as bigint


def decode(bits: np.ndarray, n_cities: int) -> np.ndarray:
    """(B, num_qubits) uint8 bits -> (B, n_cities) int64 tours."""
    out = np.empty((len(bits), n_cities), dtype=np.int64)
    _rows(bits, n_cities, bigint.n_limbs(bits.shape[1]), bigint.radix_groups(range(2, n_cities + 1)), out)
    return out


@jit
def unrank(x, n, fact, digits, remaining, out):
    """
    out = LehmerEncoding.decode of rank x (any size: the digits are those
    of x % n!): the factorial digits (fact = radix_groups(2..n): digits[j]
    for radix j + 2), then pick the digit-th unused city, radix n first.
    Destroys x. Also the last step of the random encoding.
    """
    bigint.digits(x, fact[0], fact[1], fact[2], digits)
    for j in range(n):  # the cities not used yet, in increasing order
        remaining[j] = j
    for t in range(n):  # out[t] = remaining.pop(digit)
        k = digits[n - 2 - t] if t < n - 1 else 0
        out[t] = remaining[k]
        for j in range(k, n - 1 - t):
            remaining[j] = remaining[j + 1]


@jit
def _rows(bits, n, L, fact, out):
    """Every row: int(bitstring, 2), unranked (fact = radix_groups(2..n))."""
    B, q = bits.shape
    x = np.zeros(L, np.int64)
    digits = np.zeros(max(n - 1, 1), np.int64)
    remaining = np.zeros(n, np.int64)
    for b in range(B):
        bigint.load_bits(bits[b], 0, q, False, x)
        unrank(x, n, fact, digits, remaining, out[b])
