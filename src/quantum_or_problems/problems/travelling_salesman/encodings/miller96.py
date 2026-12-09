"""
tsp_problem/encodings/miller96.py

Miller, Pritikin & Sudborough (1996), "Bounded dilation maps of hypercubes
into Cayley graphs on the symmetric group", Math. Systems Theory 29,
551-572: the corrected construction (the "miller" encoding is the original
implementation, kept unchanged for the existing results; it is far from
one-to-one, e.g. 768 tours for 2^15 bitstrings at 9 cities).

One step (Section 2, Steps 1-4 and Lemma 4) adds k cities to a tour of n
with k*p + r bits: k - r "small" values c in [1, 2^p] (p bits each) and r
"large" values in [1, 2^(p+1)] (p + 1 bits each). With
M_t = 2^p + ceil(t 2^p / k), 0 <= t <= k:

    Code(x)  each large value's interval: I_0 = [1, M_r], then
             I_d = (M_{r+d-1}, M_{r+d}], 1 <= d <= k - r;
    [V;r,k]  the vector of symbols s_m (small c_m) / z(m, d) (large m, in
             I_d), built recursively from Code (Step 3a);
    g        z(m, 0) -> the large value, z(m, d > 0) -> shifted into
             (M_{m-1}, M_m] (Step 3b); all values in [1, M_r];
    f        repeated values of g replaced by letters above M_r (Step 4);
    tour     previous tour relabelled v -> alpha_f(v + k), followed by f
             (Lemma 4's beta_I, alpha_f closing the paths of D(f)).

Departures from the paper, each needed for the map to be one-to-one (all
checked exhaustively in tests/test_miller_variants.py):
    1. Intervals open on the left, (M_t, M_{t+1}], as the paper's shift rule
       uses them; Step 2 prints [M_t, M_{t+1}), which makes shifted values
       collide with small ones.
    2. Step 4: a repeated value of g at position i becomes M_r + 1 + j, j
       the position of its most recent earlier occurrence. The paper's
       N_i (one letter per position) is not one-to-one for k >= 3: g =
       (1,2,1) and (1,2,2) both give (1,2,N_3). Same alphabet size,
       M_r + k - 1, and a change of g at one position still changes f in at
       most three positions.
    3. Steps only where the construction is one-to-one: 2 <= k <= 2^p
       (Lemma 2), 1 <= r < k, alphabet M_r + k - 1 <= n + k, and no source
       interval I_d longer than its target (M_{m-1}, M_m] (the paper's
       claim that every shift lands inside fails when the ceilings make the
       interval lengths uneven, e.g. k=5, p=3, r=3).
Lemma 4's dilation condition (2^p <= n, n + k < 2^(p+1)) is never met from
a base of 2 or 3 cities, so it is not imposed: no proven bound on the
dilation, measured at most 12 transpositions per bit flip up to 58 cities.

The plan (steps (k, p, r) from a base of 2 or 3 cities, the most bits) is
computed once per number of cities.
"""

import itertools
import math
from functools import lru_cache

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz

from ..kernels import miller96 as kernel
from ._base import TSPEncoding

SMALL, LARGE = 0, 1


def thresholds(k: int, p: int) -> list[int]:
    """M_t = 2^p + ceil(t 2^p / k), 0 <= t <= k (M_k = 2^(p+1))."""
    return [(2**p) + -(-t * (2**p) // k) for t in range(k + 1)]


def _lengths_ok(M: list[int], r: int) -> bool:
    """Every source interval (M_t, M_t+1], t >= r, fits in every target, t < r."""
    lengths = [M[t + 1] - M[t] for t in range(len(M) - 1)]
    return max(lengths[r:]) <= min(lengths[:r])


def step_ok(n: int, k: int, p: int, r: int) -> bool:
    """A step adding k cities to n with k*p + r bits is one-to-one (module doc, 3)."""
    if not (2 <= k <= 2**p and 1 <= r < k):
        return False
    M = thresholds(k, p)
    return M[r] <= n + 1 and _lengths_ok(M, r)


def _best_step(n: int, k: int):
    """(bits, p, r) of the step adding k cities to n with the most bits, or None."""
    best = None
    for p in range(max(1, (k - 1).bit_length()), (n + 1).bit_length() + 1):
        for r in range(k - 1, 0, -1):
            if step_ok(n, k, p, r):
                if best is None or k * p + r > best[0]:
                    best = (k * p + r, p, r)
                break
    return best


@lru_cache(maxsize=None)
def plan(N: int) -> tuple[int, int, tuple]:
    """(bits, base size 2 or 3, steps (k, p, r) in order) for N cities."""
    if N < 2:
        raise ValueError("miller96 needs at least 2 cities")
    dp = {2: (1, ()), 3: (2, ())}
    for target in range(4, N + 1):
        best = None
        for n in range(2, target - 1):
            step = _best_step(n, target - n)
            if step is not None and n in dp:
                bits = dp[n][0] + step[0]
                if best is None or bits > best[0]:
                    best = (bits, dp[n][1] + ((target - n, step[1], step[2]),))
        dp[target] = best
    bits, steps = dp[N]
    return bits, N - sum(k for k, _, _ in steps), steps


def code_vector(code, k: int, r: int) -> list[tuple[int, int, int]]:
    """
    [V; r, k] (Step 3a) for V = code: entries (SMALL, m, 0) for s_m and
    (LARGE, m, d) for z(m, d), m 0-indexed. Built as the recursion unrolls:
    start from s_1..s_{k-r}; for each large m, append z(m, 0), and if
    d = V_m > 0 put z(m, d) where s_d was and move s_d to the end.
    """
    vec = [(SMALL, m, 0) for m in range(k - r)]
    for m, d in enumerate(code):
        vec.append((LARGE, m, 0))
        if d:
            pos = vec.index((SMALL, d - 1, 0))
            vec[pos] = (LARGE, m, d)
            vec[-1] = (SMALL, d - 1, 0)
    return vec


class _Step:
    """One step (k, p, r) adding k cities to n, its bits starting at `start`."""

    __slots__ = ("k", "p", "r", "n", "start", "M")

    def __init__(self, k, p, r, n, start):
        self.k, self.p, self.r, self.n, self.start = k, p, r, n, start
        self.M = thresholds(k, p)

    @property
    def num_bits(self):
        return self.k * self.p + self.r

    def values(self, bitstring: str) -> list[int]:
        """Step 1: c_1..c_k (k - r small on p bits, r large on p + 1 bits)."""
        c, at = [], self.start
        for j in range(self.k):
            width = self.p + (j >= self.k - self.r)
            c.append(1 + int(bitstring[at:at + width], 2))
            at += width
        return c

    def code(self, c) -> list[int]:
        """Step 2: interval index of each large value."""
        M, r = self.M, self.r
        out = []
        for v in c[self.k - r:]:
            if v <= M[r]:
                out.append(0)
            else:
                out.append(next(d for d in range(1, self.k - r + 1) if M[r + d - 1] < v <= M[r + d]))
        return out

    def suffix(self, c) -> list[int]:
        """f: the k new cities' labels (Steps 2-4)."""
        M, k, r = self.M, self.k, self.r
        g = []
        for kind, m, d in code_vector(self.code(c), k, r):
            if kind == SMALL:
                g.append(c[m])
            else:
                v = c[k - r + m]
                g.append(v if d == 0 else v - M[r + d - 1] + M[m])
        f, last = [], {}
        for i, v in enumerate(g):
            f.append(M[r] + 1 + last[v] if v in last else v)
            last[v] = i
        return f

    def alpha(self, f) -> list[int]:
        """alpha_f on 1..n+k (Lemma 4): i -> f_i for i <= k, paths of D(f) closed."""
        k = self.k
        a = list(range(self.n + k + 1))
        for i in range(1, k + 1):
            a[i] = f[i - 1]
        in_f = set(f)
        for start in range(1, k + 1):
            if start in in_f:
                continue
            cur = start
            while cur <= k:
                cur = a[cur]
            a[cur] = start
        return a

    def apply(self, bitstring: str, prev: list) -> list:
        """Tour on n + k cities (1-indexed) from the tour `prev` on n."""
        a = self.alpha(self.suffix(self.values(bitstring)))
        return [a[v + self.k] for v in prev] + a[1:self.k + 1]

    def unapply(self, tour: list):
        """(bits of this step, previous tour) such that apply gives `tour`, or None."""
        k, n, r, p, M = self.k, self.n, self.r, self.p, self.M
        f = tour[n:]
        if len(set(f)) != k or max(f) > M[r] + k - 1:
            return None
        a = self.alpha(f)
        inv = {v: i for i, v in enumerate(a)}
        prev = [inv[v] - k for v in tour[:n]]
        if sorted(prev) != list(range(1, n + 1)):
            return None
        g = []
        for i, v in enumerate(f):
            if v <= M[r]:
                g.append(v)
            elif v - M[r] - 1 < i:
                g.append(g[v - M[r] - 1])
            else:
                return None
        for code in itertools.product(range(k - r + 1), repeat=r):
            c = [None] * k
            for (kind, m, d), v in zip(code_vector(code, k, r), g):
                c[m if kind == SMALL else k - r + m] = v if kind == SMALL or d == 0 else v + M[r + d - 1] - M[m]
            if all(1 <= c[j] <= 2**p for j in range(k - r)) and all(
                1 <= c[j] <= 2 ** (p + 1) for j in range(k - r, k)
            ) and self.code(c) == list(code) and self.suffix(c) == f:
                widths = [p + (j >= k - r) for j in range(k)]
                return "".join(format(v - 1, f"0{w}b") for v, w in zip(c, widths)), prev
        return None


_BASE3 = {"00": [1, 2, 3], "01": [2, 1, 3], "10": [3, 2, 1], "11": [2, 3, 1]}


@lru_cache(maxsize=None)
def _compiled_plan(N: int) -> tuple[int, int, tuple]:
    """(bits, base size, _Step objects in order)."""
    bits, base_n, steps = plan(N)
    compiled, start, n = [], 1 if base_n == 2 else 2, base_n
    for k, p, r in steps:
        compiled.append(_Step(k, p, r, n, start))
        start += k * p + r
        n += k
    assert start == bits
    return bits, base_n, tuple(compiled)


@lru_cache(maxsize=None)
def _kernel_tables(N: int) -> tuple:
    _, base_n, steps = _compiled_plan(N)
    return kernel.tables(base_n, steps)


class Miller96Encoding(TSPEncoding):
    """
    Miller et al. (1996), corrected to be one-to-one (module docstring).
    Bitstring = [base bits | step 1 bits | step 2 bits | ...].
    """

    name = "miller96"

    def num_qubits(self, n_cities: int) -> int:
        return plan(n_cities)[0]

    def decode(self, bitstring: str, n_cities: int) -> list:
        bits, base_n, steps = _compiled_plan(n_cities)
        if len(bitstring) != bits:
            raise ValueError(f"miller96 for N={n_cities} expects {bits} bits, got {len(bitstring)}.")
        if base_n == 2:
            tour = [1, 2] if bitstring[0] == "0" else [2, 1]
        else:
            tour = list(_BASE3[bitstring[:2]])
        for step in steps:
            tour = step.apply(bitstring, tour)
        return [city - 1 for city in tour]

    def encode(self, tour, n_cities: int) -> str:
        """
        The bitstring decoding to `tour` (0-indexed), the inverse of decode.
        Tries every Code of each step ((k - r + 1)^r): for checks, not for
        hot loops.

        Raises:
            ValueError: `tour` is not in the image.
        """
        _, base_n, steps = _compiled_plan(n_cities)
        cur, parts = [int(c) + 1 for c in tour], []
        for step in reversed(steps):
            res = step.unapply(cur)
            if res is None:
                raise ValueError(f"tour {list(tour)} is not reachable by miller96 for N={n_cities}")
            part, cur = res
            parts.append(part)
        base = {(1, 2): "0", (2, 1): "1"} if base_n == 2 else {tuple(v): b for b, v in _BASE3.items()}
        if tuple(cur) not in base:
            raise ValueError(f"tour {list(tour)} is not reachable by miller96 for N={n_cities}")
        return base[tuple(cur)] + "".join(reversed(parts))

    def _decode_batch(self, bits, n_cities: int):
        return kernel.decode(bits, n_cities, _kernel_tables(n_cities))

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        return np.full(self.num_qubits(n_cities) * p, math.pi / 2)
