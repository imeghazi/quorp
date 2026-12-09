"""
Miller96Encoding.decode of every row (see kernels/__init__.py): the same
steps as miller96._Step.apply, from the same plan (miller96._compiled_plan).
"""

import numpy as np

from .._numba import jit


def tables(base_n: int, steps) -> tuple:
    """The plan as arrays: base size, then per step k, p, r, n (cities
    before the step), first bit, and the thresholds M (padded)."""
    S = len(steps)
    K = max((s.k for s in steps), default=1)
    kpr = np.array([[s.k, s.p, s.r, s.n, s.start] for s in steps], dtype=np.int64).reshape(S, 5)
    M = np.zeros((S, K + 1), dtype=np.int64)
    for i, s in enumerate(steps):
        M[i, : s.k + 1] = s.M
    return base_n, kpr, M


def decode(bits: np.ndarray, n_cities: int, plan_tables: tuple) -> np.ndarray:
    """(B, num_qubits) uint8 bits -> (B, n_cities) int64 tours, 0-indexed."""
    out = np.empty((len(bits), n_cities), dtype=np.int64)
    _rows(bits, n_cities, *plan_tables, out)
    out -= 1
    return out


@jit
def _rows(bits, N, base_n, kpr, Mt, out):
    B = bits.shape[0]
    K = Mt.shape[1] - 1
    tour = np.empty(N, np.int64)
    nxt = np.empty(N, np.int64)
    c = np.empty(K, np.int64)
    code = np.empty(K, np.int64)
    kind = np.empty(K, np.int64)
    em = np.empty(K, np.int64)
    ed = np.empty(K, np.int64)
    g = np.empty(K, np.int64)
    f = np.empty(K, np.int64)
    last = np.empty(N + 2, np.int64)
    alpha = np.empty(N + 1, np.int64)
    in_f = np.zeros(N + 1, np.bool_)
    for b in range(B):
        if base_n == 2:
            if bits[b, 0] == 0:
                tour[0], tour[1] = 1, 2
            else:
                tour[0], tour[1] = 2, 1
        else:  # miller96._BASE3
            v = bits[b, 0] * 2 + bits[b, 1]
            if v == 0:
                tour[0], tour[1], tour[2] = 1, 2, 3
            elif v == 1:
                tour[0], tour[1], tour[2] = 2, 1, 3
            elif v == 2:
                tour[0], tour[1], tour[2] = 3, 2, 1
            else:
                tour[0], tour[1], tour[2] = 2, 3, 1
        for s in range(kpr.shape[0]):
            k, p, r, n, at = kpr[s, 0], kpr[s, 1], kpr[s, 2], kpr[s, 3], kpr[s, 4]
            Mr = Mt[s, r]
            # Step 1: values
            for j in range(k):
                width = p + 1 if j >= k - r else p
                x = 0
                for t in range(at, at + width):
                    x = 2 * x + bits[b, t]
                c[j] = x + 1
                at += width
            # Step 2: Code
            for m in range(r):
                v = c[k - r + m]
                d = 0
                if v > Mr:
                    d = 1
                    while not (Mt[s, r + d - 1] < v <= Mt[s, r + d]):
                        d += 1
                code[m] = d
            # Step 3a: [V; r, k]
            L = k - r
            for j in range(L):
                kind[j], em[j], ed[j] = 0, j, 0
            for m in range(r):
                kind[L], em[L], ed[L] = 1, m, 0
                L += 1
                d = code[m]
                if d > 0:
                    pos = 0
                    while not (kind[pos] == 0 and em[pos] == d - 1):
                        pos += 1
                    kind[pos], em[pos], ed[pos] = 1, m, d
                    kind[L - 1], em[L - 1], ed[L - 1] = 0, d - 1, 0
            # Step 3b: g; Step 4: f
            for v in range(Mr + 1):
                last[v] = -1
            for i in range(k):
                if kind[i] == 0:
                    v = c[em[i]]
                else:
                    v = c[k - r + em[i]]
                    if ed[i] > 0:
                        v = v - Mt[s, r + ed[i] - 1] + Mt[s, em[i]]
                g[i] = v
                f[i] = v if last[v] < 0 else Mr + 1 + last[v]
                last[v] = i
            # Lemma 4: alpha_f, then relabel and append
            n_new = n + k
            for v in range(n_new + 1):
                alpha[v] = v
                in_f[v] = False
            for i in range(k):
                alpha[i + 1] = f[i]
                in_f[f[i]] = True
            for start in range(1, k + 1):
                if in_f[start]:
                    continue
                cur = start
                while cur <= k:
                    cur = alpha[cur]
                alpha[cur] = start
            for j in range(n):
                nxt[j] = alpha[tour[j] + k]
            for j in range(k):
                nxt[n + j] = alpha[j + 1]
            for j in range(n_new):
                tour[j] = nxt[j]
        for j in range(N):
            out[b, j] = tour[j]
