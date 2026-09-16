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
            gain = compute_2opt(tour, i, j, n, distance_matrix)
            if gain != None and gain > best_gain:
                best_gain = gain
                best_move = (i, j)

    if best_move is None:
        return None

    i, j = best_move
    move = np.arange(n)
    move[i + 1 : j + 1] = move[i + 1 : j + 1][::-1]
    return move


def best_improving_2opt_move_by_avg_gain(
    sample: list[list], distance_matrix: np.ndarray
) -> np.ndarray | None:
    expectation_value_per_move = {}
    num_tours = len(sample)
    n = len(sample[0])

    for t in range(num_tours):
        num_move = 0
        for i in range(n - 1):
            for j in range(i + 1, n):
                if (i, j) not in expectation_value_per_move:
                    expectation_value_per_move[(i, j)] = 0
                gain = compute_2opt(sample[t], i, j, n, distance_matrix)
                if gain != None:
                    expectation_value_per_move[(i, j)] += gain
                num_move += 1

    for key, value in expectation_value_per_move.items():
        expectation_value_per_move[key] = value / num_tours

    best_move = max(expectation_value_per_move)

    if expectation_value_per_move[best_move] <= 0:
        return None

    i, j = best_move
    move = np.arange(n)
    move[i + 1 : j + 1] = move[i + 1 : j + 1][::-1]

    return move


def compute_2opt(tour, i, j, n, distance_matrix):
    a, b = tour[i], tour[(i + 1) % n]
    c, d = tour[j], tour[(j + 1) % n]
    if len({a, b, c, d}) < 4:
        return
    old = distance_matrix[a][b] + distance_matrix[c][d]
    new = distance_matrix[a][c] + distance_matrix[b][d]
    gain = old - new
    return gain
