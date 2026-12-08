"""TruncatedGroupEncoding.decode of every row (see kernels/__init__.py)."""

import numpy as np

from .._numba import jit
from . import _bigint as bigint
from . import _ranking as ranking


def decode(bits: np.ndarray, n_cities: int, fmt, unranker) -> np.ndarray:
    """
    (B, num_qubits) uint8 bits -> (B, n_cities) int64 tours, for the
    encoding's RankingFormat and GroupUnranker.
    """
    out = np.empty((len(bits), n_cities), dtype=np.int64)
    _rows(
        bits, bigint.n_limbs(fmt.size.bit_length()),
        *ranking.format_arrays(fmt), *ranking.unranker_arrays(unranker), out,
    )
    return out


@jit
def _rows(bits, L, widths, offsets, radices, levels, forms, out):
    """Every row: the block rank, unranked in the group."""
    B = bits.shape[0]
    n = out.shape[1]
    x = np.zeros(L, np.int64)
    digits = np.zeros(levels[0].shape[0], np.int64)
    tmp = np.zeros(n, np.int64)
    for b in range(B):
        ranking.block_rank(bits[b], 0, widths, offsets, radices, x)
        ranking.group_unrank(x, levels, forms, digits, out[b], tmp)
