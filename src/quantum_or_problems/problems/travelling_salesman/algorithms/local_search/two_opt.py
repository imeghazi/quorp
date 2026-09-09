"""
algorithms/local_search/two_opt.py

Single best-improving 2-opt move, expressed as a positional permutation
so it can be composed with an encoding's decode function.
"""

import numpy as np


def best_improving_2opt_move(
    tour: list, distance_matrix: np.ndarray
) -> np.ndarray | None:
    """
    Finds the best-improving 2-opt move on `tour` (segment reversal).

    Args:
        tour:            current tour, list of city indices.
        distance_matrix: pairwise distance matrix.

    Returns:
        A positional permutation array `move` of length len(tour), such
        that applying it to any tour with `np.array(tour)[move]` performs
        the reversal, or None if no improving move exists.
    """
    n = len(tour)
    best_gain = 0.0
    best_move = None

    for i in range(n - 1):
        for j in range(i + 1, n):
            a, b = tour[i], tour[(i + 1) % n]
            c, d = tour[j], tour[(j + 1) % n]
            if len({a, b, c, d}) < 4:
                continue
            old = distance_matrix[a][b] + distance_matrix[c][d]
            new = distance_matrix[a][c] + distance_matrix[b][d]
            gain = old - new
            if gain > best_gain:
                best_gain = gain
                best_move = (i, j)

    if best_move is None:
        return None

    i, j = best_move
    move = np.arange(n)
    move[i + 1 : j + 1] = move[i + 1 : j + 1][::-1]
    return move
