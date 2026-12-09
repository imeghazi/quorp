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

    # The move with the best average gain (max over the values, not the keys).
    best_move = max(expectation_value_per_move, key=expectation_value_per_move.get)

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


def reversal_move(n: int, i: int, j: int) -> np.ndarray:
    """Positional permutation reversing positions i+1..j (the 2-opt (i, j))."""
    move = np.arange(n)
    move[i + 1 : j + 1] = move[i + 1 : j + 1][::-1]
    return move


def random_2opt_move(n: int, rng=np.random) -> np.ndarray:
    """
    A uniformly random valid 2-opt move (improving or not), as a positional
    permutation. Valid pairs (i, j), i < j, are those whose four endpoints
    are distinct: j - i >= 2 and not (i = 0, j = n - 1).

    Args:
        n:   number of cities (>= 4; below, no valid 2-opt exists).
        rng: object with randint(low, high), e.g. np.random (seeded per run
             by the experiment) or a np.random.RandomState.

    Raises:
        ValueError: if n < 4.
    """
    if n < 4:
        raise ValueError(f"A 2-opt move needs at least 4 cities, got {n}.")
    pairs = [(i, j) for i in range(n - 1) for j in range(i + 2, n) if not (i == 0 and j == n - 1)]
    i, j = pairs[rng.randint(0, len(pairs))]
    return reversal_move(n, i, j)


def tour_length(tour, distance_matrix: np.ndarray) -> float:
    """Length of the closed tour."""
    t = np.asarray(tour)
    return float(distance_matrix[t, np.roll(t, -1)].sum())


def two_opt_descent(
    tour, distance_matrix: np.ndarray, max_moves: int | None = None
) -> tuple[list, list[float], int]:
    """
    Best-improvement 2-opt descent from `tour`, until no improving move is
    left (a 2-opt local optimum) or `max_moves` moves are made.

    Returns:
        (final tour, costs, n_pairs_tested): costs[k] is the tour length
        after k moves (costs[0]: the start tour), so the cost after any
        K <= len(costs) - 1 moves can be read afterwards; n_pairs_tested
        counts the (i, j) pairs examined (n(n-1)/2 per search).
    """
    tour = list(tour)
    n = len(tour)
    costs = [tour_length(tour, distance_matrix)]
    n_pairs = 0
    while max_moves is None or len(costs) - 1 < max_moves:
        move = best_improving_2opt_move_np(tour, distance_matrix)
        n_pairs += n * (n - 1) // 2
        if move is None:
            break
        tour = np.asarray(tour)[move].tolist()
        costs.append(tour_length(tour, distance_matrix))
    return tour, costs, n_pairs


def best_improving_2opt_move_np(tour, distance_matrix: np.ndarray) -> np.ndarray | None:
    """
    best_improving_2opt_move, vectorized: same move (the first (i, j) in
    lexicographic order with the largest strictly positive gain, the gains
    computed with the same floating-point operations), about n times faster.
    """
    t = np.asarray(tour)
    n = len(t)
    d = np.asarray(distance_matrix, dtype=float)
    a, b = t, np.roll(t, -1)  # edge (a_i, b_i) leaves position i
    old = d[a, b]
    gain = (old[:, None] + old[None, :]) - (d[a[:, None], a[None, :]] + d[b[:, None], b[None, :]])
    i, j = np.triu_indices(n, k=2)
    valid = ~((i == 0) & (j == n - 1))
    i, j, g = i[valid], j[valid], gain[i[valid], j[valid]]
    if g.size == 0 or g.max() <= 0:
        return None
    k = int(np.argmax(g))
    return reversal_move(n, int(i[k]), int(j[k]))
