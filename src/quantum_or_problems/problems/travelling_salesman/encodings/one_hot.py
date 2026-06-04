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
        Converts a bitstring to a permutation via one-hot encoding.
        Strictly validates TSP constraints. Raises ValueError if invalid.
        """
        expected_len = n_cities ** 2
        if len(bitstring) != expected_len:
            raise ValueError(f"Invalid bitstring size: {bitstring}")

        tour = []
        
        for t in range(n_cities):
            cities_at_t = [
                city for city in range(n_cities) 
                if bitstring[city * n_cities + t] == "1"
            ]
            
            if len(cities_at_t) != 1:
                raise ValueError(f"Multiple cities at time {t}: {bitstring}")
            
            tour.append(cities_at_t[0])
            
        if len(set(tour)) != n_cities:
            raise ValueError(f"Invalid tour length: {bitstring}")
            
        return tour

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)
