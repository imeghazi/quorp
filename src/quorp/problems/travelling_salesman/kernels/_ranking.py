"""RankingFormat ranks and GroupUnranker, shared by the group encodings."""

import numpy as np

from .._numba import jit
from . import _bigint as bigint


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
    level). Cached on the unranker.
    """
    if not hasattr(unranker, "_kernel_arrays"):
        levels = unranker._levels
        n = len(levels[0][1][0]) if levels else 0
        sizes = np.array([size for size, _ in levels], dtype=np.int64)
        forms = np.zeros((len(levels), max(sizes, default=1), n), dtype=np.int64)
        for lv, (_, by_digit) in enumerate(levels):
            forms[lv, : len(by_digit)] = by_digit
        unranker._kernel_arrays = bigint.radix_groups(sizes), forms
    return unranker._kernel_arrays


@jit
def block_rank(bits, start, widths, offsets, radices, x):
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
        bigint.mul_add_small(x, radices[blk], digit)
        pos += w


@jit
def group_unrank(x, levels, forms, digits, gamma, tmp):
    """GroupUnranker: digits by the level sizes (level 0 first; levels =
    radix_groups(sizes)), then gamma = forms[0][d0][forms[1][d1][...]].
    Destroys x."""
    bigint.digits(x, levels[0], levels[1], levels[2], digits)
    last = digits.shape[0] - 1
    n = gamma.shape[0]
    for i in range(n):
        gamma[i] = forms[last, digits[last], i]
    for lv in range(last - 1, -1, -1):
        for i in range(n):
            tmp[i] = forms[lv, digits[lv], gamma[i]]
        gamma[:] = tmp
