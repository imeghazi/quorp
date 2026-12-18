"""GroupEncoding.decode of every row (see kernels/__init__.py)."""

import math

import numpy as np

from .._numba import jit
from . import _bigint as bigint
from . import _fenwick as fenwick
from . import _ranking as ranking


def decode(bits: np.ndarray, n_cities: int, group_format, unranker, coset_format) -> np.ndarray:
    """
    (B, num_qubits) uint8 bits -> (B, n_cities) int64 tours: tour[i] =
    gamma[sigma[i]], gamma from the group block (group_format, unranker),
    sigma from the coset block (coset_format).

    Raises:
        RuntimeError: invalid branch count in the coset walk (as decode).
    """
    Lg = bigint.n_limbs(group_format.size.bit_length())
    Lc = bigint.n_limbs(coset_format.size.bit_length())
    out = np.empty((len(bits), n_cities), dtype=np.int64)
    status = _rows(
        bits, group_format.num_bits,
        Lg, *ranking.format_arrays(group_format), *ranking.unranker_arrays(unranker),
        Lc, *ranking.format_arrays(coset_format), *coset_tables(n_cities, Lc),
        out,
    )
    if status < 0:
        raise RuntimeError("Invalid branch count")
    return out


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
            cs[level, f] = bigint.int_to_limbs(h // g[f], L)
            cs_float[level, f] = float(h // g[f]) or 1.0
            if f:
                cf[level, f] = bigint.int_to_limbs(h // g[f - 1], L)
    return cs, cf, cs_float


@jit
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
    fenwick.fill(singles, n, 0)
    n_singles = 0
    if odd:
        fenwick.add(singles, n, n - 1, 1)
        n_singles = 1
    odd_left = odd
    f = m
    for level in range(n):
        cs = cs_tab[level, f]
        free_min = 2 * (m - f)
        if n_singles == 0:  # only the free orbit (decode: k <= cf, or invalid)
            if f == 0 or not bigint.less(K, cf_tab[level, f]):
                return False
            take_free = True
        else:
            lo = n_singles - 1 if (odd_left and f) else n_singles
            u = bigint.floordiv_sub(K, cs, cs_float[level, f], n + 1, tmp)  # K = K % cs
            take_free = f > 0 and lo <= u < lo + 2 * f
            if take_free:  # back to decode's k - lo * cs
                bigint.add_mul_small(K, cs, u - lo)
            else:
                rank = u if u < lo else u - 2 * f
                if rank >= n_singles:
                    return False
                point = fenwick.kth(singles, n, rank)
                fenwick.add(singles, n, point, -1)
                n_singles -= 1
                if point == n - 1 and odd:
                    odd_left = False
        if take_free:
            point = free_min
            fenwick.add(singles, n, free_min + 1, 1)  # its partner
            n_singles += 1
            f -= 1
        sigma[level] = point
    return True


@jit
def _rows(bits, split, Lg, widths_g, offsets_g, radices_g, levels, forms,
          Lc, widths_c, offsets_c, radices_c, cs_tab, cf_tab, cs_float, out):
    """Every row: tour[i] = gamma[sigma[i]]. Returns -1 if a coset index
    has an invalid branch count, else 0."""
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
        ranking.block_rank(bits[b], 0, widths_g, offsets_g, radices_g, xg)
        ranking.group_unrank(xg, levels, forms, digits, gamma, tmp)
        ranking.block_rank(bits[b], split, widths_c, offsets_c, radices_c, K)
        if not _coset_unrank(K, n, cs_tab, cf_tab, cs_float, sigma, singles, tmp_c):
            return -1
        for i in range(n):
            out[b, i] = gamma[sigma[i]]
    return 0
