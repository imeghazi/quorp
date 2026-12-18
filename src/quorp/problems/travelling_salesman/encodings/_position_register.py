"""
tsp_problem/encodings/_position_register.py

Internal helpers of the binary position register, the measured output of
encodings decoded in the circuit (Miller94Encoding, decoding="quantum"):
reading the tour from it, and its cost Hamiltonian.

TSP cost as a HOBO (higher-order binary optimisation) Hamiltonian over a
binary position register: register c (w = ceil(log2 n) qubits, most
significant bit first, qubits [c*w, (c+1)*w)) holds the position of city c.

    H = sum_{u != v} W[u, v] * S(p_u, p_v),   S(a, b) = [b == (a + 1) mod n]

equals the tour cost (sum_t W[tour_t, tour_{t+1}]) on every register state
that is a permutation, also for asymmetric W. S is 0 when a register holds
a value >= n (such states are not permutations).

S depends only on the two register values, so its expansion in Z products
(Walsh transform on 2w bits, at most 4^w terms) is computed once and reused
for every pair of cities, scaled by W. Terms of (u, v) and (v, u) on the same
qubits are merged: at most n(n-1)/2 * 4^w terms plus a constant (about
11.5k at 10 cities). Meant for small n: the count grows like n^2 * 4^w.

    register_width(n)                       w
    positions_to_tour(bits, n)              measured registers -> tours
    successor_walsh(n)                      the expansion of S
    hobo_terms(W)                           HoboTerms (compact form)
    hobo_pauli(W, num_qubits)               [(coef, "IZZI..."), ...]
    hobo_energies(terms, bits)              energy of each measured row
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


def register_width(n: int) -> int:
    """Qubits per city register: ceil(log2 n) (at least 1)."""
    return max(1, (n - 1).bit_length())


def positions_to_tour(bits: np.ndarray, n: int) -> np.ndarray | None:
    """
    (B, n*w) uint8 register bits -> (B, n) tours (tour[pos[c]] = c), or None
    when a row is not a permutation.
    """
    w = register_width(n)
    bits = np.asarray(bits, dtype=np.int64).reshape(len(bits), n, w)
    pos = bits @ (1 << np.arange(w - 1, -1, -1))
    if not (np.sort(pos, axis=1) == np.arange(n)).all():
        return None
    return np.argsort(pos, axis=1)


@lru_cache(maxsize=None)
def successor_walsh(n: int) -> tuple[np.ndarray, np.ndarray]:
    """
    S(a, b) = [b == (a+1) mod n] (a, b < n; 0 otherwise) as
    sum_mask coef[mask] * prod_{bits j in mask} Z_j over the 2w bits
    (a's w bits then b's, most significant first; bit j of the 2w is mask
    bit 2w-1-j). Returns (masks, coefs) of the non-zero terms.
    """
    w = register_width(n)
    size = 1 << (2 * w)
    f = np.zeros(size)
    for a in range(n):
        f[(a << w) | ((a + 1) % n)] = 1.0
    # Walsh-Hadamard: coef[S] = 2^-2w sum_x f(x) (-1)^{popcount(S & x)}
    h = f.copy()
    step = 1
    while step < size:
        h = h.reshape(-1, 2, step)
        h = np.stack((h[:, 0] + h[:, 1], h[:, 0] - h[:, 1]), axis=1).reshape(size)
        step *= 2
    h /= size
    masks = np.nonzero(np.abs(h) > 1e-15)[0]
    return masks, h[masks]


@dataclass(frozen=True)
class HoboTerms:
    """H = constant + sum_t coefs[t] * prod_{q in qubits[t]} Z_q."""

    constant: float
    coefs: np.ndarray
    qubits: tuple[tuple[int, ...], ...]
    num_register_qubits: int


def hobo_terms(distance_matrix, offset: int = 0) -> HoboTerms:
    """
    The HOBO of the tour cost for distance_matrix, registers starting at
    qubit `offset`.
    """
    W = np.asarray(distance_matrix, dtype=float)
    n = W.shape[0]
    w = register_width(n)
    masks, coefs = successor_walsh(n)
    # mask bit k <-> bit j = 2w-1-k of (a bits, b bits): local qubit offsets
    local = []
    for m in masks:
        local.append([2 * w - 1 - k for k in range(2 * w) if (m >> k) & 1])
    merged: dict[tuple[int, ...], float] = {}
    constant = 0.0
    for u in range(n):
        for v in range(n):
            if u == v or W[u, v] == 0:
                continue
            ru, rv = offset + u * w, offset + v * w
            for js, c in zip(local, coefs):
                key = tuple(sorted(ru + j if j < w else rv + j - w for j in js))
                if key:
                    merged[key] = merged.get(key, 0.0) + W[u, v] * c
                else:
                    constant += W[u, v] * c
    keys = [k for k, c in merged.items() if abs(c) > 1e-12]
    return HoboTerms(
        constant=constant,
        coefs=np.array([merged[k] for k in keys]),
        qubits=tuple(keys),
        num_register_qubits=n * w,
    )


def hobo_pauli(distance_matrix, num_qubits: int | None = None, offset: int = 0) -> list:
    """
    The HOBO as [(coef, pauli_str)] (character q acts on qubit q), strings
    of length num_qubits (default: the registers only). The constant is the
    all-identity term.
    """
    t = hobo_terms(distance_matrix, offset)
    num_qubits = offset + t.num_register_qubits if num_qubits is None else num_qubits
    out = [(t.constant, "I" * num_qubits)]
    for c, qs in zip(t.coefs, t.qubits):
        s = ["I"] * num_qubits
        for q in qs:
            s[q] = "Z"
        out.append((float(c), "".join(s)))
    return out


@lru_cache(maxsize=8)
def _incidence(qubits: tuple, width: int) -> np.ndarray:
    M = np.zeros((len(qubits), width), dtype=np.float32)
    for t, qs in enumerate(qubits):
        M[t, list(qs)] = 1.0
    return M


def hobo_energies(terms: HoboTerms, bits: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """
    <b|H|b> for every row b of (B, >= offset + n*w) uint8 bits: each Z
    product is (-1)^(parity of its qubits), computed for all terms at once
    as a matrix product.
    """
    bits = np.asarray(bits)
    M = _incidence(terms.qubits, bits.shape[1])
    out = np.empty(len(bits))
    for s in range(0, len(bits), chunk):
        parity = (bits[s:s + chunk].astype(np.float32) @ M.T).astype(np.int64) & 1
        out[s:s + chunk] = terms.constant + (1 - 2 * parity) @ terms.coefs
    return out
