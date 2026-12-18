"""hashlib.blake2b of a one-block message (unkeyed), for the random encoding."""

import numpy as np

from .._numba import jit

_IV = np.array(
    [
        0x6A09E667F3BCC908, 0xBB67AE8584CAA73B, 0x3C6EF372FE94F82B, 0xA54FF53A5F1D36F1,
        0x510E527FADE682D1, 0x9B05688C2B3E6C1F, 0x1F83D9ABFB41BD6B, 0x5BE0CD19137E2179,
    ],
    dtype=np.uint64,
)
_SIGMA = np.array(
    [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
        [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
        [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
        [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
        [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
        [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
        [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
        [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
        [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    ],
    dtype=np.int64,
)


@jit
def _rotr(x, r):
    return (x >> np.uint64(r)) | (x << np.uint64(64 - r))


@jit
def _g(a, b, c, d, x, y):
    """BLAKE2b's mixing function G on four state words."""
    a = a + b + x
    d = _rotr(d ^ a, 32)
    c = c + d
    b = _rotr(b ^ c, 24)
    a = a + b + y
    d = _rotr(d ^ a, 16)
    c = c + d
    b = _rotr(b ^ c, 63)
    return a, b, c, d


@jit
def blake2b(msg, n, digest_size, m, out):
    """
    out[:digest_size] = hashlib.blake2b(msg[:n], digest_size=digest_size)
    .digest() (unkeyed, 1 <= n <= 128: one block). m: (16,) uint64 work
    array; msg must be 128 bytes, zero past n. The state stays in 16
    local words (registers), 64-bit sums wrap as in the spec.
    """
    m[:] = 0
    for w in range((n + 7) // 8):  # words past the message stay 0
        word = np.uint64(0)
        for k in range(7, -1, -1):
            word = (word << np.uint64(8)) | np.uint64(msg[8 * w + k])
        m[w] = word
    h0 = _IV[0] ^ np.uint64(0x01010000 ^ digest_size)
    v0, v1, v2, v3, v4, v5, v6, v7 = h0, _IV[1], _IV[2], _IV[3], _IV[4], _IV[5], _IV[6], _IV[7]
    v8, v9, v10, v11 = _IV[0], _IV[1], _IV[2], _IV[3]
    v12, v13, v14, v15 = _IV[4] ^ np.uint64(n), _IV[5], ~_IV[6], _IV[7]  # counter, last block
    for r in range(12):
        s = _SIGMA[r % 10]
        v0, v4, v8, v12 = _g(v0, v4, v8, v12, m[s[0]], m[s[1]])
        v1, v5, v9, v13 = _g(v1, v5, v9, v13, m[s[2]], m[s[3]])
        v2, v6, v10, v14 = _g(v2, v6, v10, v14, m[s[4]], m[s[5]])
        v3, v7, v11, v15 = _g(v3, v7, v11, v15, m[s[6]], m[s[7]])
        v0, v5, v10, v15 = _g(v0, v5, v10, v15, m[s[8]], m[s[9]])
        v1, v6, v11, v12 = _g(v1, v6, v11, v12, m[s[10]], m[s[11]])
        v2, v7, v8, v13 = _g(v2, v7, v8, v13, m[s[12]], m[s[13]])
        v3, v4, v9, v14 = _g(v3, v4, v9, v14, m[s[14]], m[s[15]])
    h = (
        h0 ^ v0 ^ v8, _IV[1] ^ v1 ^ v9, _IV[2] ^ v2 ^ v10, _IV[3] ^ v3 ^ v11,
        _IV[4] ^ v4 ^ v12, _IV[5] ^ v5 ^ v13, _IV[6] ^ v6 ^ v14, _IV[7] ^ v7 ^ v15,
    )
    for k in range(digest_size):
        out[k] = np.uint8((h[k // 8] >> np.uint64(8 * (k % 8))) & np.uint64(0xFF))
