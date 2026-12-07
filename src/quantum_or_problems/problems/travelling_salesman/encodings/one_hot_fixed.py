"""
tsp_problem/encodings/one_hot_fixed.py

One-hot encoding with city 0 fixed at position 0: (n-1)² qubits.

Qubit (c - 1) * (n - 1) + (t - 1) is x_{c,t}, "city c (1..n-1) is visited at
position t (1..n-1)". This is the layout of the constraint-preserving QAOA
(Hadfield et al. 2019): with an XY mixer on each position register
{x_{c,t} : c} and an initial state that is a valid tour, every position
keeps exactly one city.
"""

import math

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz

from ._base import TSPEncoding


class OneHotFixedEncoding(TSPEncoding):
    """
    One-hot encoding of the n-1 cities after city 0, (n-1)² qubits; not all
    bitstrings are valid tours (decode returns None).
    """

    name = "one_hot_fixed"

    def num_qubits(self, n_cities: int) -> int:
        return (n_cities - 1) ** 2

    @staticmethod
    def qubit(c: int, t: int, n_cities: int) -> int:
        """Index of x_{c,t} (city c, position t, both in 1..n-1)."""
        return (c - 1) * (n_cities - 1) + (t - 1)

    def decode(self, bitstring: str, n_cities: int) -> list | None:
        m = n_cities - 1
        if len(bitstring) != m * m:
            return None
        tour = [0]
        for t in range(1, n_cities):
            cities = [c for c in range(1, n_cities) if bitstring[self.qubit(c, t, n_cities)] == "1"]
            if len(cities) != 1:
                return None
            tour.append(cities[0])
        if len(set(tour)) != n_cities:
            return None
        return tour

    def encode(self, tour: list, n_cities: int) -> str:
        """Bitstring of a tour (rotated so that it starts at city 0)."""
        k = tour.index(0)
        tour = tour[k:] + tour[:k]
        bits = ["0"] * self.num_qubits(n_cities)
        for t, c in enumerate(tour[1:], start=1):
            bits[self.qubit(c, t, n_cities)] = "1"
        return "".join(bits)

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        return np.full(self.num_qubits(n_cities) * p, math.pi / 2)
