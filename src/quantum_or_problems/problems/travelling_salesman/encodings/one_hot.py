"""
tsp_problem/encodings/one_hot.py

One Hot encoding for TSP.
Encodes a permutation of n cities using n² qubits.
"""

import math
import numpy as np
from ._base import TSPEncoding
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz


class OneHotEncoding(TSPEncoding):
    """
    One hot encoding.

    Maps n registers of n qubits to permutations.
    Uses n² qubits — not all bitstrings are valid tours.
    """

    @property
    def name(self) -> str:
        return "one_hot"

    def num_qubits(self, n_cities: int) -> int:
        return pow(n_cities, 2)

    def decode(self, bitstring: str, n_cities: int) -> list:
        """
        Converts a bitstring to a permutation via one hot encoding.

        Args:
            bitstring: binary string (MSB first).
            n_cities:  number of cities.

        Returns:
            List of city indices (0-indexed tour).
        """
        tour = []
        for indice in range(n_cities):
            for city in range(n_cities):
                if bitstring[city] == "1":
                    tour.append(city)
                    break
        return tour

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)
