"""
tsp_problem/encodings/_numba_decode.py

decode_batch of the Lehmer, Gray-Trotter, random and group encodings,
compiled with numba (optional: `uv sync --extra fast`; without numba,
decode_batch returns None and the rows are decoded one by one).

Each kernel loops over the rows and replays the steps of the encoding's
decode, so it gives the same tours (tests/test_batch_decode.py checks it
against decode). Ranks exceed 64 bits from 21 cities (21! > 2^63): they
are held as big integers, int64 arrays of 16-bit limbs, most significant
first (every intermediate stays below 2^63: a limb times a multiplier
< 2^46, plus the carry).

Numpy array operations over the rows were tried first: exact, but at most
~4x faster than decode and slower for Lehmer and random past 29 cities
(thousands of small array operations, integer divisions); compiled loops
avoid both.
"""

import math

import numpy as np

try:
    import numba
except ImportError:  # optional dependency
    numba = None

AVAILABLE = numba is not None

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
    Consecutive radices grouped by products below 2^46, so that _digits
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


def format_arrays(fmt) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A RankingFormat as (block widths, offsets, radices) int64 arrays."""
    return (
        np.array(fmt.fmt, dtype=np.int64),
        np.array(fmt.offsets, dtype=np.int64),
        np.array(fmt.radices, dtype=np.int64),
    )


def unranker_arrays(unranker) -> tuple[tuple, np.ndarray]:
    """
    A GroupUnranker as (levels, forms): levels = radix_groups(level sizes)
    (its digits, one big division per group of levels), forms[level,
    digit] = the array form selected by that digit (padded to the largest
    level).
    """
    if not hasattr(unranker, "_numba_arrays"):
        levels = unranker._levels
        n = len(levels[0][1][0]) if levels else 0
        sizes = np.array([size for size, _ in levels], dtype=np.int64)
        forms = np.zeros((len(levels), max(sizes, default=1), n), dtype=np.int64)
        for lv, (_, by_digit) in enumerate(levels):
            forms[lv, : len(by_digit)] = by_digit
        unranker._numba_arrays = radix_groups(sizes), forms
    return unranker._numba_arrays


def coset_tables(n: int, L: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The branch counts of column_coset_unrank, for every level and number
    f of free blocks: cs = h // |G_f| (a singleton) and cf = h // |G_{f-1}|
    (the free orbit), h = (unfixed - 1)!, |G_f| = 2^f f!, and cs as a
    float (the walk's quotient estimates). Only the (level, f) that a walk
    can reach are filled (they fit in L - 1 limbs).
    """
    m = n // 2
    g = [(2**f) * math.factorial(f) for f in range(m + 1)]
    cs = np.zeros((n, m + 1, L), dtype=np.int64)
    cf = np.zeros((n, m + 1, L), dtype=np.int64)
    cs_float = np.ones((n, m + 1))
    for level in range(n):
        unfixed = n - level
        h = math.factorial(unfixed - 1)
        for f in range(max(0, m - level), min(m, unfixed // 2) + 1):
            cs[level, f] = int_to_limbs(h // g[f], L)
            cs_float[level, f] = float(h // g[f]) or 1.0
            if f:
                cf[level, f] = int_to_limbs(h // g[f - 1], L)
    return cs, cf, cs_float


def _jit(fn):
    return numba.njit(cache=False, nogil=True)(fn) if AVAILABLE else fn


# ---------------------------------------------------------------------------
# Big integers: int64 arrays of 16-bit limbs, most significant first
# ---------------------------------------------------------------------------


@_jit
def _load_bits(row, start, end, lsb_first, x):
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


@_jit
def _set_bit(x, p):
    """x += 2^p (bit p is 0)."""
    L = x.shape[0]
    x[L - 1 - p // 16] |= np.int64(1) << (p % 16)


@_jit
def _divmod_small(x, d):
    """x //= d in place, return x % d (1 <= d < 2^46)."""
    r = np.int64(0)
    for i in range(x.shape[0]):
        cur = (r << 16) | x[i]
        q = cur // d
        x[i] = q
        r = cur - q * d
    return r


@_jit
def _digits(x, radices, products, ends, digits):
    """
    digits[j] = digit of x for radices[j] (mixed radix, radices[0] least
    significant), x //= prod(radices) in place: one big division per
    group of radices (radix_groups), the digits from its remainder.
    """
    start = 0
    for g in range(products.shape[0]):
        r = _divmod_small(x, products[g])
        for j in range(start, ends[g]):
            q = r // radices[j]
            digits[j] = r - q * radices[j]
            r = q
        start = ends[g]


@_jit
def _mul_add_small(x, m, a):
    """x = x * m + a in place (0 <= m, a < 2^46). Returns the carry out (0 if it fits)."""
    carry = np.int64(a)
    for i in range(x.shape[0] - 1, -1, -1):
        cur = x[i] * m + carry
        x[i] = cur & 0xFFFF
        carry = cur >> 16
    return carry


@_jit
def _less(x, y):
    """x < y."""
    for i in range(x.shape[0]):
        if x[i] != y[i]:
            return x[i] < y[i]
    return False


@_jit
def _sub(x, y):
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


@_jit
def _to_float(x):
    v = 0.0
    for i in range(x.shape[0]):
        v = v * 65536.0 + x[i]
    return v


@_jit
def _floordiv_sub(x, y, y_float, bound, tmp):
    """
    q = x // y for y >= 1 with q < bound (small), and x -= q * y in place.
    A float estimate (y_float: y as a float), corrected to the exact
    quotient.
    """
    q = np.int64(math.floor(_to_float(x) / y_float))
    q = min(max(q, 0), bound - 1)
    while True:  # q * y > x: one too many
        tmp[:] = y
        _mul_add_small(tmp, q, 0)
        if not _less(x, tmp):
            break
        q -= 1
    _sub(x, tmp)
    while not _less(x, y):  # one too few
        _sub(x, y)
        q += 1
    return q


@_jit
def _add_mul_small(x, y, m):
    """x += y * m in place (0 <= m < 2^46; the sum must fit)."""
    carry = np.int64(0)
    for i in range(x.shape[0] - 1, -1, -1):
        cur = x[i] + y[i] * m + carry
        x[i] = cur & 0xFFFF
        carry = cur >> 16


# Fenwick trees over n slots (tree[1..n]): which slots are set, the k-th
# set slot in O(log n) instead of a walk over the slots.


@_jit
def _fen_fill(tree, n, value):
    """Every slot set (value 1) or none (value 0)."""
    tree[0] = 0
    for i in range(1, n + 1):
        tree[i] = (i & -i) if value else 0


@_jit
def _fen_add(tree, n, slot, delta):
    """Set (delta 1) or clear (delta -1) one slot (0-based)."""
    i = slot + 1
    while i <= n:
        tree[i] += delta
        i += i & -i


@_jit
def _fen_kth(tree, n, k):
    """The k-th (0-based) set slot, in increasing order."""
    pos = 0
    rem = k + 1
    step = 1
    while step * 2 <= n:
        step *= 2
    while step:
        if pos + step <= n and tree[pos + step] < rem:
            pos += step
            rem -= tree[pos]
        step //= 2
    return pos


@_jit
def _lehmer_unrank(x, n, fact, digits, remaining, out):
    """
    out = LehmerEncoding.decode of rank x (any size: the digits are those
    of x % n!): the factorial digits (fact = radix_groups(2..n): digits[j]
    for radix j + 2), then pick the digit-th unused city, radix n first.
    Destroys x.
    """
    _digits(x, fact[0], fact[1], fact[2], digits)
    for j in range(n):  # the cities not used yet, in increasing order
        remaining[j] = j
    for t in range(n):  # out[t] = remaining.pop(digit)
        k = digits[n - 2 - t] if t < n - 1 else 0
        out[t] = remaining[k]
        for j in range(k, n - 1 - t):
            remaining[j] = remaining[j + 1]


# ---------------------------------------------------------------------------
# Lehmer and Gray-Trotter
# ---------------------------------------------------------------------------


@_jit
def lehmer(bits, n, L, fact, out):
    """LehmerEncoding.decode of every row: int(bitstring, 2), unranked
    (fact = radix_groups(2..n))."""
    B, q = bits.shape
    x = np.zeros(L, np.int64)
    digits = np.zeros(max(n - 1, 1), np.int64)
    remaining = np.zeros(n, np.int64)
    for b in range(B):
        _load_bits(bits[b], 0, q, False, x)
        _lehmer_unrank(x, n, fact, digits, remaining, out[b])


@_jit
def gray_trotter(bits, n, L, down, out):
    """
    GrayTrotterEncoding.decode of every row. Gray -> binary by a prefix
    XOR; positions[i - 1] = the digit of radix i (divisions by n, ..., 2:
    the same digits as rank % n!); the direction of i from the parity of
    the quotient q_i after the division by i, rebuilt from the digits as
    for the reduced rank (q_1 = 0, q_i = positions[i - 2] + (i - 1) q_{i-1});
    then decode's placements, the empty slots in a Fenwick tree.
    down = radix_groups(n, n-1, ..., 2).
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
        _digits(x, down[0], down[1], down[2], digits)  # radices n, ..., 2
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
        _fen_fill(empty, n, 1)
        for i in range(n - 1, -1, -1):
            k = i - positions[i] if forward[i] else positions[i]
            slot = _fen_kth(empty, n, k)
            _fen_add(empty, n, slot, -1)
            out[b, slot] = i


# ---------------------------------------------------------------------------
# Random: Feistel permutation with a BLAKE2b round function
# ---------------------------------------------------------------------------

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
@_jit
def _rotr(x, r):
    return (x >> np.uint64(r)) | (x << np.uint64(64 - r))


@_jit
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


@_jit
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


@_jit
def random_tsp(bits, n, L, fact, half, n_fact, seed, out):
    """
    RandomTSP.decode of every row: x = the bits read least significant
    first, reduced mod n! (factorial digits, recombined); the Feistel
    rounds on the halves (L, R) as bit arrays, round function blake2b(seed
    + R little-endian + round), cycle-walking while >= n!; then the Lehmer
    unranking (fact = radix_groups(2..n)).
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
        _load_bits(bits[b], 0, q, True, x)  # int(bitstring[::-1], 2)
        _digits(x, fact[0], fact[1], fact[2], digits)  # x % n!
        x[:] = 0
        for i in range(n, 1, -1):
            _mul_add_small(x, i, digits[i - 2])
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
                    _set_bit(x, p)
                if hi[p]:
                    _set_bit(x, p + half)
            if _less(x, n_fact):
                break
        _lehmer_unrank(x, n, fact, digits, remaining, out[b])


# ---------------------------------------------------------------------------
# Group encodings
# ---------------------------------------------------------------------------


@_jit
def _block_rank(bits, start, widths, offsets, radices, x):
    """
    RankingFormat.rank of bits[start:]: each block's Gray word, minus its
    offset (0 below it), combined most significant block first.
    """
    x[:] = 0
    pos = start
    for blk in range(widths.shape[0]):
        w = widths[blk]
        digit = np.int64(0)
        if w:
            acc, index = 0, np.int64(0)
            for t in range(w):
                acc ^= bits[pos + t]
                index = (index << 1) | acc
            if index >= offsets[blk]:
                digit = index - offsets[blk]
        _mul_add_small(x, radices[blk], digit)
        pos += w


@_jit
def _group_unrank(x, levels, forms, digits, gamma, tmp):
    """GroupUnranker: digits by the level sizes (level 0 first; levels =
    radix_groups(sizes)), then gamma = forms[0][d0][forms[1][d1][...]].
    Destroys x."""
    _digits(x, levels[0], levels[1], levels[2], digits)
    last = digits.shape[0] - 1
    n = gamma.shape[0]
    for i in range(n):
        gamma[i] = forms[last, digits[last], i]
    for lv in range(last - 1, -1, -1):
        for i in range(n):
            tmp[i] = forms[lv, digits[lv], gamma[i]]
        gamma[:] = tmp


@_jit
def truncated_group(bits, L, widths, offsets, radices, levels, forms, out):
    """TruncatedGroupEncoding.decode of every row."""
    B = bits.shape[0]
    n = out.shape[1]
    x = np.zeros(L, np.int64)
    digits = np.zeros(levels[0].shape[0], np.int64)
    tmp = np.zeros(n, np.int64)
    for b in range(B):
        _block_rank(bits[b], 0, widths, offsets, radices, x)
        _group_unrank(x, levels, forms, digits, out[b], tmp)


@_jit
def _coset_unrank(K, n, cs_tab, cf_tab, cs_float, sigma, singles, tmp):
    """
    column_coset_unrank(n, k) for K = k (0-based), big integer: the same
    walk, the branch counts of (level, free blocks f) from the tables.
    Returns False if a branch count is invalid (decode raises then).

    What the walk's structure gives without scanning the points:
    - the free blocks are taken smallest first: after t of them, the free
      orbit's minimum is 2t;
    - the singletons below it are the partners 2b + 1 of the taken blocks
      (b < t), the one above it the odd point n - 1 (odd n, not taken yet):
      lo = number of singletons - that point;
    - with a singleton left, cs divides h exactly and cf = 2f cs, so one
      division u = K // cs gives the branch: u < lo a singleton below the
      free orbit, lo <= u < lo + 2f the free orbit, above it the singleton
      of rank u - 2f; the singletons' ranks from a Fenwick tree (singles).
    """
    m = n // 2
    odd = n % 2 == 1
    _fen_fill(singles, n, 0)
    n_singles = 0
    if odd:
        _fen_add(singles, n, n - 1, 1)
        n_singles = 1
    odd_left = odd
    f = m
    for level in range(n):
        cs = cs_tab[level, f]
        free_min = 2 * (m - f)
        if n_singles == 0:  # only the free orbit (decode: k <= cf, or invalid)
            if f == 0 or not _less(K, cf_tab[level, f]):
                return False
            take_free = True
        else:
            lo = n_singles - 1 if (odd_left and f) else n_singles
            u = _floordiv_sub(K, cs, cs_float[level, f], n + 1, tmp)  # K = K % cs
            take_free = f > 0 and lo <= u < lo + 2 * f
            if take_free:  # back to decode's k - lo * cs
                _add_mul_small(K, cs, u - lo)
            else:
                rank = u if u < lo else u - 2 * f
                if rank >= n_singles:
                    return False
                point = _fen_kth(singles, n, rank)
                _fen_add(singles, n, point, -1)
                n_singles -= 1
                if point == n - 1 and odd:
                    odd_left = False
        if take_free:
            point = free_min
            _fen_add(singles, n, free_min + 1, 1)  # its partner
            n_singles += 1
            f -= 1
        sigma[level] = point
    return True


@_jit
def group(bits, split, Lg, widths_g, offsets_g, radices_g, levels, forms,
          Lc, widths_c, offsets_c, radices_c, cs_tab, cf_tab, cs_float, out):
    """GroupEncoding.decode of every row: tour[i] = gamma[sigma[i]].
    Returns -1 if a coset index has an invalid branch count, else 0."""
    B = bits.shape[0]
    n = out.shape[1]
    xg = np.zeros(Lg, np.int64)
    K = np.zeros(Lc, np.int64)
    digits = np.zeros(levels[0].shape[0], np.int64)
    gamma = np.zeros(n, np.int64)
    sigma = np.zeros(n, np.int64)
    tmp = np.zeros(n, np.int64)
    singles = np.zeros(n + 1, np.int64)  # Fenwick tree of the singleton points
    tmp_c = np.zeros(Lc, np.int64)
    for b in range(B):
        _block_rank(bits[b], 0, widths_g, offsets_g, radices_g, xg)
        _group_unrank(xg, levels, forms, digits, gamma, tmp)
        _block_rank(bits[b], split, widths_c, offsets_c, radices_c, K)
        if not _coset_unrank(K, n, cs_tab, cf_tab, cs_float, sigma, singles, tmp_c):
            return -1
        for i in range(n):
            out[b, i] = gamma[sigma[i]]
    return 0
