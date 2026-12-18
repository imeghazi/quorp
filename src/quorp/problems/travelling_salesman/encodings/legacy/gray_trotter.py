"""
Legacy copy of encodings/gray_trotter.py as of commit 594ab1a (before the batch
decoders): decode one bitstring at a time, no decode_batch (inherits
TSPEncoding.decode_batch -> None). Kept for comparisons with GrayTrotterEncoding;
registered as "legacy_gray_trotter" (only once this package is imported).

quantum_or_lib/encodings/gray_trotter.py

Gray-Trotter encoding for TSP.
Uses the Johnson-Trotter algorithm combined with a Gray code
to reduce the Hamming distance between adjacent permutations,
improving ansatz expressibility.
"""

import math
from functools import lru_cache

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz

from .._base import TSPEncoding


def _gray_to_int(gray_str: str) -> int:
    """Converts a Gray code binary string to its standard integer rank.

    Prefix XOR of the bits by doubling shifts (n ^= n >> 1, >> 2, >> 4, ...):
    O(log bits) big-integer operations instead of one per bit.
    """
    n = int(gray_str, 2)
    shift = 1
    while n >> shift:
        n ^= n >> shift
        shift <<= 1
    return n


class LegacyGrayTrotterEncoding(TSPEncoding):
    """
    Gray-Trotter encoding.

    Bitstrings are interpreted as Gray codes and mapped to permutations
    using the Evan-Steinhaus–Johnson–Trotter algorithm.
    """

    name = "legacy_gray_trotter"

    @staticmethod
    @lru_cache(maxsize=None)
    def _factorial(n: int) -> int:
        return math.factorial(n)

    def num_qubits(self, n_cities: int) -> int:
        """Requires ceil(log2(n!)) qubits."""
        return math.ceil(math.log2(math.factorial(n_cities)))

    def decode(self, bitstring: str, n_cities: int) -> list:
        """
        Decodes via Gray code -> rank -> Trotter permutation.

        Args:
            bitstring: binary string from measurement.
            n_cities:  number of cities.

        Returns:
            List of city indices (0-indexed).
        """
        # 1. Get rank from Gray string
        rank = _gray_to_int(bitstring)

        # 2. Modulo factorial to safely map out-of-bounds measurements
        rank = rank % self._factorial(n_cities)

        # 3. Trotter rank-to-permutation O(n^2), on plain lists
        positions = [0] * n_cities
        forward = [False] * n_cities
        for i in range(n_cities, 0, -1):
            q = rank // i
            positions[i - 1] = rank - (q * i)  # Equivalent to rank % i
            forward[i - 1] = q % 2 == 0
            rank = q

        permu = [0] * n_cities
        for i in range(n_cities - 1, -1, -1):
            if forward[i]:
                real_pos, sens = n_cities - 1, -1
            else:
                real_pos, sens = 0, 1
            target, j = positions[i], 0

            # permu initialized to 0 acts as the "empty" marker.
            # City 0 is placed last, neatly overwriting the final 0 marker.
            while j != target or permu[real_pos] != 0:
                if permu[real_pos] == 0:
                    j += 1
                real_pos += sens

            permu[real_pos] = i

        return permu

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)
