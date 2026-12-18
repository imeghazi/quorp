"""RandomTSP.decode of every row (see kernels/__init__.py)."""

import numpy as np

from .._numba import jit
from . import _bigint as bigint
from . import lehmer
from ._blake2b import blake2b


def decode(bits: np.ndarray, n_cities: int, half_bits: int, n_fact: int, seed: bytes) -> np.ndarray:
    """
    (B, num_qubits) uint8 bits -> (B, n_cities) int64 tours, for the
    RandomTSP of these Feistel halves (half_bits), n! and seed bytes.
    """
    L = bigint.n_limbs(2 * half_bits)
    out = np.empty((len(bits), n_cities), dtype=np.int64)
    _rows(
        bits, n_cities, L, bigint.radix_groups(range(2, n_cities + 1)), half_bits,
        bigint.int_to_limbs(n_fact, L), np.frombuffer(seed, dtype=np.uint8), out,
    )
    return out


@jit
def _rows(bits, n, L, fact, half, n_fact, seed, out):
    """
    Every row: x = the bits read least significant first, reduced mod n!
    (factorial digits, recombined); the Feistel rounds on the halves
    (L, R) as bit arrays, round function blake2b(seed + R little-endian +
    round), cycle-walking while >= n!; then the Lehmer unranking
    (fact = radix_groups(2..n)).
    """
    B, q = bits.shape
    byte_len = (half + 7) // 8
    msg_len = 8 + byte_len + 1
    x = np.zeros(L, np.int64)
    digits = np.zeros(max(n - 1, 1), np.int64)
    remaining = np.zeros(n, np.int64)
    lo = np.zeros(half, np.uint8)  # R, least significant bit first
    hi = np.zeros(half, np.uint8)  # L
    tmp = np.zeros(half, np.uint8)
    msg = np.zeros(128, np.uint8)
    digest = np.zeros(64, np.uint8)
    m = np.zeros(16, np.uint64)
    for b in range(B):
        bigint.load_bits(bits[b], 0, q, True, x)  # int(bitstring[::-1], 2)
        bigint.digits(x, fact[0], fact[1], fact[2], digits)  # x % n!
        x[:] = 0
        for i in range(n, 1, -1):
            bigint.mul_add_small(x, i, digits[i - 2])
        while True:
            for p in range(half):  # x -> (L, R) bits
                lo[p] = (x[L - 1 - p // 16] >> (p % 16)) & 1
                hi[p] = (x[L - 1 - (p + half) // 16] >> ((p + half) % 16)) & 1
            for i in range(8):
                msg[i] = seed[i]
            for rnd in range(4):
                for k in range(byte_len):
                    byte = 0
                    for t in range(8):
                        p = 8 * k + t
                        if p < half and lo[p]:
                            byte |= 1 << t
                    msg[8 + k] = byte
                msg[8 + byte_len] = rnd
                blake2b(msg, msg_len, byte_len, m, digest)
                for p in range(half):  # L, R = R, L ^ f
                    tmp[p] = lo[p]
                    lo[p] = hi[p] ^ ((digest[p // 8] >> (p % 8)) & 1)
                    hi[p] = tmp[p]
            x[:] = 0
            for p in range(half):
                if lo[p]:
                    bigint.set_bit(x, p)
                if hi[p]:
                    bigint.set_bit(x, p + half)
            if bigint.less(x, n_fact):
                break
        lehmer.unrank(x, n, fact, digits, remaining, out[b])
