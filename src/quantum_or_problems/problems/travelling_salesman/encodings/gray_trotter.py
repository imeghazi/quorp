"""
quantum_or_lib/encodings/gray_trotter.py

Gray-Trotter encoding for TSP.
Uses the Johnson-Trotter algorithm combined with a Gray code
to reduce the Hamming distance between adjacent permutations,
improving ansatz expressibility.
"""

import math
import numpy as np
from ._base import TSPEncoding
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz


def _gray_to_int(gray_str: str) -> int:
    """Converts a Gray code binary string to its standard integer rank."""
    n = int(gray_str, 2)
    mask = n >> 1
    while mask:
        n ^= mask
        mask >>= 1
    return n


class GrayTrotterEncoding(TSPEncoding):
    """
    Gray-Trotter encoding.

    Bitstrings are interpreted as Gray codes and mapped to permutations
    using the Evan-Steinhaus–Johnson–Trotter algorithm.
    """

    @property
    def name(self) -> str:
        return "gray_trotter"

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
        nb_soluce = math.factorial(n_cities)
        rank = rank % nb_soluce

        # 3. Trotter rank-to-permutation O(n^2)
        dt = np.dtype([("pos", "int"), ("sens", "bool")])
        permu = np.zeros(n_cities, dtype=int)
        pos = np.zeros(n_cities, dtype=dt)

        # Precompute positions and directions
        for i in range(n_cities, 0, -1):
            q = rank // i
            pos[i - 1]["pos"] = rank - (q * i)  # Equivalent to rank % i
            pos[i - 1]["sens"] = (q % 2 == 0)
            rank = q

        # Construct the permutation
        for i in range(n_cities - 1, -1, -1):
            if pos[i]["sens"]:
                real_pos = n_cities - 1
                j = 0
                sens = -1
            else:
                real_pos = 0
                j = 0
                sens = 1

            # Note: permu initialized to 0 acts as the "empty" marker.
            # City 0 is placed last, neatly overwriting the final 0 marker.
            while j != pos[i]["pos"] or permu[real_pos] != 0:
                if permu[real_pos] != 0:
                    real_pos += sens
                else:
                    real_pos += sens
                    j += 1
                    
            permu[real_pos] = i

        return permu.tolist()

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)