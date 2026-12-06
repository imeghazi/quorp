"""
tsp_problem/encodings/_ranking.py

Bit layout of a rank in [0, N): a mixed-radix number whose digits are each
stored on a block of qubits, read as a Gray code with the first `offset`
words left unused (truncated).

    generate_ranking_format(chain, N)          blocks following a division
                                               chain (group coordinate:
                                               blocks never cross a level)
    generate_ranking_format_cosets(chain, N)   same, but consecutive levels
                                               may merge into one block when
                                               it saves bits (coset coordinate)
    RankingFormat                              bitstring <-> rank

All computations are on the radices (O(n) numbers, each <= n or a product of
a few of them): nothing is enumerated or cached.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# Runs whose product exceeds this are kept whole (not factored via
# _best_split). Lower it if _best_split gets too slow on big merged runs.
_WHOLE_THRESHOLD = 4096


def _multiplicative_partitions(v, min_factor=2):
    """All non-decreasing tuples of factors >= 2 whose product is v."""
    if v == 1:
        yield ()
        return
    for f in range(min_factor, math.isqrt(v) + 1):
        if v % f == 0:
            for rest in _multiplicative_partitions(v // f, f):
                yield (f,) + rest
    yield (v,)


def _waste(p: int) -> int:
    """Unused words of a block holding p values: 2^bits(p) - p."""
    return (1 << (p - 1).bit_length()) - p


def _best_ordering(pieces):
    """Order blocks within a ratio: highest per-block waste first,
    exact (power-of-two) blocks last.
    Examples: {3,2} -> [3,2], {5,2} -> [5,2], {4,3} -> [3,4]."""
    return sorted(pieces, key=_waste, reverse=True)


def _best_split(v):
    """Ordered factorization of v (> 1) minimizing (total_bits, per-block
    wastes sorted descending, #pieces).

    'Lose the fewest words per block': total unused words in the joint
    bucket is factorization-invariant, so the real objective is to shrink
    the worst individual block's waste, then the next worst, etc."""
    if v <= 1:
        return [v]
    candidates = []
    for fac in _multiplicative_partitions(v):
        pieces = _best_ordering(fac)
        bits = sum((p - 1).bit_length() for p in pieces)
        deltas = tuple(sorted((_waste(p) for p in pieces), reverse=True))
        candidates.append(((bits, deltas, len(pieces)), pieces))
    _, best_pieces = min(candidates, key=lambda item: item[0])
    return list(best_pieces)


def _blocks(values):
    """(bits, truncated words) per block value."""
    fmt, truncated = [], []
    for v in values:
        bits = 0 if v <= 1 else (v - 1).bit_length()
        fmt.append(bits)
        truncated.append((1 << bits) - v if v > 1 else 0)
    return fmt, truncated


def generate_ranking_format(neighbors, n_line):
    """
    Block decomposition minimizing (total bits, wasted words per block).

    First domain value = n_line // neighbors[0]; then ratios
    neighbors[i] // neighbors[i+1]. Each raw value is factored into the
    piece decomposition minimizing total wasted binary words, blocks
    ordered descending (wasteful odd part first, exact 2s last).

    Args:
        neighbors: division chain, descending, ending at 1.
        n_line:    the number of ranks N.

    Returns:
        (fmt, truncated_size): bits and unused words of each block.
    """
    if not neighbors:
        return [], []
    denom = neighbors[0]
    first_val = n_line // denom if denom > 0 else 0
    values = _best_split(first_val)

    for i in range(len(neighbors) - 1):
        a, b = neighbors[i], neighbors[i + 1]
        if b <= 0:
            continue
        assert a % b == 0, f"non-exact division {a}//{b} — chain would be distorted {neighbors}"
        values.extend(_best_split(a // b))

    return _blocks(values)


def generate_ranking_format_cosets(neic, n_line=None, max_window=8):
    """
    Qubit format for the coset coordinate, with cross-level merging.

    `neic` is the cumulative coset chain (descending, ending at 1), `n_line`
    the full coset index |S_n : G|. Radices are the chain ratios
    neic[i] // neic[i+1], prefixed by the leading scale digit
    n_line // neic[0]. Consecutive radices (including the scale) may merge
    into a single block whenever merging saves bits — legal on the coset
    side because the global coordinate carries no internal operation.
    Singleton runs are always admissible, so the DP always has a solution.
    Within a merged run, _best_split still applies its usual factorization
    (small values only; run products above _WHOLE_THRESHOLD are kept whole).

    Dynamic programming in O(L * max_window), L = number of radices.

    Returns:
        (fmt, truncated_size) like generate_ranking_format.
    """
    neic = sorted(neic, reverse=True)
    n_line = int(n_line) if n_line is not None else neic[0]

    # --- radices: chain ratios + leading scale digit ----------------------
    radices = []
    for i in range(len(neic) - 1):
        a, b = neic[i], neic[i + 1]
        if a <= 1:
            break
        assert a % b == 0, f"non-exact division {a}//{b} in coset chain"
        radices.append(a // b)
    scale = n_line // neic[0]
    if scale > 1:
        radices = [scale] + radices
    assert math.prod(radices) == n_line, (
        f"radices {radices} multiply to {math.prod(radices)} != n_line {n_line}"
    )

    L = len(radices)
    INF = float("inf")

    # --- DP over suffix positions -----------------------------------------
    # best_bits[i] = minimal total bits to cover radices[i:].
    best_bits = [INF] * (L + 1)
    best_bits[L] = 0
    parents = [[] for _ in range(L + 1)]
    for j in range(L, 0, -1):
        if best_bits[j] == INF:
            continue
        run_prod = 1
        i = j - 1
        while i >= 0 and (j - i) <= max_window:
            run_prod *= radices[i]
            cand = best_bits[j] + (run_prod - 1).bit_length()
            if cand < best_bits[i]:
                best_bits[i] = cand
                parents[i] = [j]
            elif cand == best_bits[i]:
                parents[i].append(j)
            i -= 1

    # --- all minimum-bit segmentations, tie-break on waste -----------------
    segmentations = []

    def backtrace(pos, acc):
        if pos == L:
            segmentations.append(tuple(acc))
            return
        for j in parents[pos]:
            acc.append((pos, j))
            backtrace(j, acc)
            acc.pop()

    backtrace(0, [])
    assert segmentations, "DP produced no segmentation (should be impossible)"

    best = None
    for seg in segmentations:
        values = []
        for i, j in seg:
            run_value = math.prod(radices[i:j])
            values.extend(
                _best_split(run_value) if run_value <= _WHOLE_THRESHOLD else [run_value]
            )
        fmt, trunc = _blocks(values)
        key = (len(fmt), tuple(sorted(trunc, reverse=True)))
        if best is None or key < best[0]:
            best = (key, fmt, trunc)

    _, fmt, trunc = best
    return fmt, trunc


def gray_digit(code: str, offset: int) -> int:
    """
    Digit stored in a Gray-coded block whose first `offset` words are unused.

    The word of Gray index i (i >= offset) stores i - offset; an unused word
    (i < offset) reads as 0. Computed directly, O(log bits), no lookup table.
    """
    index = int(code, 2) if code else 0
    shift = 1
    while index >> shift:
        index ^= index >> shift
        shift <<= 1
    return index - offset if index >= offset else 0


@dataclass
class RankingFormat:
    """
    Bit layout of a rank in [0, size): blocks of `fmt` bits, block i holding
    a digit of radix 2^fmt[i] - offsets[i], most significant block first.
    """

    fmt: list[int]
    offsets: list[int]
    radices: list[int] = field(init=False)
    weights: list[int] = field(init=False)
    size: int = field(init=False)

    def __post_init__(self):
        self.radices = [(1 << b) - o for b, o in zip(self.fmt, self.offsets)]
        self.size = math.prod(self.radices)
        weights, prod = [], 1
        for r in self.radices:
            prod *= r
            weights.append(self.size // prod)
        self.weights = weights
        spans, pos = [], 0
        for width, offset, weight in zip(self.fmt, self.offsets, self.weights):
            if width:  # a 0-bit block always holds digit 0
                spans.append((pos, pos + width, offset, weight))
            pos += width
        self._spans = spans

    @property
    def num_bits(self) -> int:
        return sum(self.fmt)

    def rank(self, bits: str) -> int:
        """Rank stored in `bits` (exactly num_bits characters)."""
        rank = 0
        for start, end, offset, weight in self._spans:
            index = int(bits[start:end], 2)
            shift = 1
            while index >> shift:  # Gray -> binary
                index ^= index >> shift
                shift <<= 1
            if index >= offset:
                rank += (index - offset) * weight
        return rank
