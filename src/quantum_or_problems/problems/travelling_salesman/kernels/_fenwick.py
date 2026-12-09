"""
Fenwick trees over n slots (tree[1..n], int64): which slots are set, and
the k-th set slot in O(log n) instead of a walk over the slots.
"""

from .._numba import jit


@jit
def fill(tree, n, value):
    """Every slot set (value 1) or none (value 0)."""
    tree[0] = 0
    for i in range(1, n + 1):
        tree[i] = (i & -i) if value else 0


@jit
def add(tree, n, slot, delta):
    """Set (delta 1) or clear (delta -1) one slot (0-based)."""
    i = slot + 1
    while i <= n:
        tree[i] += delta
        i += i & -i


@jit
def kth(tree, n, k):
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
