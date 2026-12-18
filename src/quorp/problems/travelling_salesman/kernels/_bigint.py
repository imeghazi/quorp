"""
Big integers for the kernels: int64 arrays of 16-bit limbs, most
significant first. Every intermediate stays below 2^63 (a limb times a
multiplier < 2^46, plus the carry).
"""

import math

import numpy as np

from .._numba import jit

LIMB_BITS = 16
_MASK = (1 << LIMB_BITS) - 1


def n_limbs(n_bits: int) -> int:
    """Limbs for integers below 2^n_bits, plus one spare (products by small factors)."""
    return max(1, -(-n_bits // LIMB_BITS)) + 1


def int_to_limbs(value: int, L: int) -> np.ndarray:
    """A Python int as (L,) limbs."""
    if value < 0 or value >> (L * LIMB_BITS):
        raise ValueError(f"{value} does not fit in {L} limbs")
    return np.array(
        [(value >> (LIMB_BITS * (L - 1 - i))) & _MASK for i in range(L)], dtype=np.int64
    )


def radix_groups(radices) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Consecutive radices grouped by products below 2^46, so that digits()
    makes one big-integer division per group instead of one per radix:
    (radices, group products, group ends) int64 arrays.
    """
    radices = [int(r) for r in radices]
    products, ends, prod = [], [], 1
    for j, r in enumerate(radices):
        if prod * r >= 1 << 46:
            products.append(prod)
            ends.append(j)
            prod = 1
        prod *= r
    if radices:
        products.append(prod)
        ends.append(len(radices))
    return (
        np.array(radices, dtype=np.int64),
        np.array(products, dtype=np.int64),
        np.array(ends, dtype=np.int64),
    )


@jit
def load_bits(row, start, end, lsb_first, x):
    """
    x = the bits row[start:end] as an integer: the first bit the most
    significant (int(bits, 2)), or the least significant if lsb_first.
    """
    x[:] = 0
    L = x.shape[0]
    w = end - start
    for j in range(w):
        p = j if lsb_first else w - 1 - j
        x[L - 1 - p // 16] |= np.int64(row[start + j]) << (p % 16)


@jit
def set_bit(x, p):
    """x += 2^p (bit p is 0)."""
    L = x.shape[0]
    x[L - 1 - p // 16] |= np.int64(1) << (p % 16)


@jit
def divmod_small(x, d):
    """x //= d in place, return x % d (1 <= d < 2^46)."""
    r = np.int64(0)
    for i in range(x.shape[0]):
        cur = (r << 16) | x[i]
        q = cur // d
        x[i] = q
        r = cur - q * d
    return r


@jit
def digits(x, radices, products, ends, out):
    """
    out[j] = digit of x for radices[j] (mixed radix, radices[0] least
    significant), x //= prod(radices) in place: one big division per
    group of radices (radix_groups), the digits from its remainder.
    """
    start = 0
    for g in range(products.shape[0]):
        r = divmod_small(x, products[g])
        for j in range(start, ends[g]):
            q = r // radices[j]
            out[j] = r - q * radices[j]
            r = q
        start = ends[g]


@jit
def mul_add_small(x, m, a):
    """x = x * m + a in place (0 <= m, a < 2^46). Returns the carry out (0 if it fits)."""
    carry = np.int64(a)
    for i in range(x.shape[0] - 1, -1, -1):
        cur = x[i] * m + carry
        x[i] = cur & 0xFFFF
        carry = cur >> 16
    return carry


@jit
def less(x, y):
    """x < y."""
    for i in range(x.shape[0]):
        if x[i] != y[i]:
            return x[i] < y[i]
    return False


@jit
def sub(x, y):
    """x -= y in place (x >= y)."""
    borrow = np.int64(0)
    for i in range(x.shape[0] - 1, -1, -1):
        cur = x[i] - y[i] - borrow
        if cur < 0:
            cur += 1 << 16
            borrow = 1
        else:
            borrow = 0
        x[i] = cur


@jit
def to_float(x):
    """x as a float (rounded)."""
    v = 0.0
    for i in range(x.shape[0]):
        v = v * 65536.0 + x[i]
    return v


@jit
def floordiv_sub(x, y, y_float, bound, tmp):
    """
    q = x // y for y >= 1 with q < bound (small), and x -= q * y in place.
    A float estimate (y_float: y as a float), corrected to the exact
    quotient.
    """
    q = np.int64(math.floor(to_float(x) / y_float))
    q = min(max(q, 0), bound - 1)
    while True:  # q * y > x: one too many
        tmp[:] = y
        mul_add_small(tmp, q, 0)
        if not less(x, tmp):
            break
        q -= 1
    sub(x, tmp)
    while not less(x, y):  # one too few
        sub(x, y)
        q += 1
    return q


@jit
def add_mul_small(x, y, m):
    """x += y * m in place (0 <= m < 2^46; the sum must fit)."""
    carry = np.int64(0)
    for i in range(x.shape[0] - 1, -1, -1):
        cur = x[i] + y[i] * m + carry
        x[i] = cur & 0xFFFF
        carry = cur >> 16
