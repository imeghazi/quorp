"""
tsp_problem/encodings/gray_trotter.py

Gray-Trotter encoding for TSP.
Uses a Gray code-ordered Lehmer code to reduce Hamming distance
between adjacent permutations, improving ansatz expressibility.
"""

import math
import numpy as np
from ._base import TSPEncoding
from .lehmer import LehmerEncoding
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz


def _gray_to_binary(n: int) -> int:
    """Converts a Gray code integer to its binary equivalent."""
    mask = n >> 1
    while mask:
        n ^= mask
        mask >>= 1
    return n


class GrayTrotterEncoding(TSPEncoding):
    """
    Gray-Trotter encoding.

    Same qubit count as Lehmer but bitstrings are interpreted as Gray codes
    before Lehmer decoding, reducing bit flip distance between adjacent tours.
    """

    def __init__(self):
        self._lehmer = LehmerEncoding()

    @property
    def name(self) -> str:
        return "gray_trotter"

    def num_qubits(self, n_cities: int) -> int:
        return self._lehmer.num_qubits(n_cities)

    def decode(self, bitstring: str, n_cities: int) -> list:
        """
        Decodes via Gray code → binary → Lehmer.

        Args:
            bitstring: binary string from measurement.
            n_cities:  number of cities.

        Returns:
            List of city indices.
        """
        gray_int = int(bitstring, 2)
        binary_int = _gray_to_binary(gray_int)
        binary_str = format(binary_int, f"0{len(bitstring)}b")
        return self._lehmer.decode(binary_str, n_cities)

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)
