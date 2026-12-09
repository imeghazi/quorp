"""GrayTrotterEncoding.decode of every row (see kernels/__init__.py)."""

import numpy as np

from .._numba import jit
from . import _bigint as bigint
from . import _fenwick as fenwick


def decode(bits: np.ndarray, n_cities: int) -> np.ndarray:
    """(B, num_qubits) uint8 bits -> (B, n_cities) int64 tours."""
    out = np.empty((len(bits), n_cities), dtype=np.int64)
    _rows(bits, n_cities, bigint.n_limbs(bits.shape[1]), bigint.radix_groups(range(n_cities, 1, -1)), out)
    return out


@jit
def _rows(bits, n, L, down, out):
    """
    Every row. Gray -> binary by a prefix XOR; positions[i - 1] = the digit
    of radix i (divisions by n, ..., 2: the same digits as rank % n!); the
    direction of i from the parity of the quotient q_i after the division
    by i, rebuilt from the digits as for the reduced rank (q_1 = 0,
    q_i = positions[i - 2] + (i - 1) q_{i-1}); then decode's placements,
    the empty slots in a Fenwick tree. down = radix_groups(n, n-1, ..., 2).
    """
    B, q = bits.shape
    x = np.zeros(L, np.int64)
    digits = np.zeros(max(n - 1, 1), np.int64)
    positions = np.zeros(n, np.int64)
    forward = np.zeros(n, np.bool_)
    empty = np.zeros(n + 1, np.int64)  # Fenwick tree of the empty slots
    for b in range(B):
        x[:] = 0
        acc = 0
        for j in range(q):  # Gray -> binary
            acc ^= bits[b, j]
            p = q - 1 - j
            x[L - 1 - p // 16] |= np.int64(acc) << (p % 16)
        bigint.digits(x, down[0], down[1], down[2], digits)  # radices n, ..., 2
        positions[0] = 0
        for i in range(2, n + 1):
            positions[i - 1] = digits[n - i]
        parity = 0
        forward[0] = True
        for i in range(2, n + 1):
            parity = (positions[i - 2] + (i - 1) * parity) & 1
            forward[i - 1] = parity == 0
        # decode's placement: city i in the positions[i]-th empty slot from
        # the right (forward) or the left; i + 1 slots are still empty.
        fenwick.fill(empty, n, 1)
        for i in range(n - 1, -1, -1):
            k = i - positions[i] if forward[i] else positions[i]
            slot = fenwick.kth(empty, n, k)
            fenwick.add(empty, n, slot, -1)
            out[b, slot] = i
