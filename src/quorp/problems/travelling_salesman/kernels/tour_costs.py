"""
Lengths of many tours (TSPProblem): one pass per tour checks it is a
permutation and adds its edges, in the same order as the numpy path
(edge 0->1, then 1->2, ..., then n-1->0), so the costs are the same floats.
"""

import numpy as np

from .._numba import jit


@jit
def tour_costs(tours, d, out):
    """
    out[b] = length of the closed tour tours[b] under distances d.

    Args:
        tours: (B, n) int64 city indices, n >= 1.
        d:     (n, n) float64 distances.
        out:   (B,) float64, filled.

    Returns:
        False as soon as a row is not a permutation of 0..n-1 (out partly
        filled), else True.
    """
    B, n = tours.shape
    seen = np.zeros(n, dtype=np.int64)
    for b in range(B):
        for i in range(n):
            c = tours[b, i]
            if c < 0 or c >= n or seen[c] == b + 1:
                return False
            seen[c] = b + 1
        total = 0.0
        for i in range(n - 1):
            total += d[tours[b, i], tours[b, i + 1]]
        out[b] = total + d[tours[b, n - 1], tours[b, 0]]
    return True
