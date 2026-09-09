"""
tsp_problem/encodings/lehmer.py

Lehmer code (factorial number system) encoding for TSP.
Encodes a permutation of n cities using ceil(log2(n!)) qubits.
"""

import math

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz

from ._base import TSPEncoding


class LehmerEncoding(TSPEncoding):
    """
    Lehmer code encoding.

    Maps integers [0, n!-1] to permutations via the factorial number system.
    Uses ceil(log2(n!)) qubits — compact but not all bitstrings are valid tours.
    """

    @property
    def name(self) -> str:
        return "lehmer"

    def num_qubits(self, n_cities: int) -> int:
        return math.ceil(math.log2(math.factorial(n_cities)))

    def decode(self, bitstring: str, n_cities: int) -> list:
        """
        Converts a bitstring to a permutation via Lehmer code.

        Args:
            bitstring: binary string (MSB first).
            n_cities:  number of cities.

        Returns:
            List of city indices (0-indexed tour).
        """
        rank = int(bitstring, 2) % math.factorial(n_cities)
        cities = list(range(n_cities))
        tour = []
        for i in range(n_cities, 0, -1):
            f = math.factorial(i - 1)
            idx = rank // f
            rank %= f
            tour.append(cities.pop(idx))
        return tour

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)
