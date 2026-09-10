"""
tsp_problem/encodings/old_group.py
"""

import math

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz

from ._base import TSPEncoding


class OldGroup(TSPEncoding):
    def __init__(self, n_cities):
        if n_cities != 4:
            raise TypeError(f"Encoding not defined for {n_cities} cities.")

    @property
    def name(self) -> str:
        return "oldGroup"

    def num_qubits(self, n_cities: int) -> int:
        return math.ceil(math.log2(math.factorial(n_cities)))

    def decode(self, bitstring: str, n_cities: int) -> list:
        if bitstring[:2] == "00":
            bitstring = "11" + bitstring[2:]
        dict = {
            "11000": [1, 2, 3, 4],
            "11001": [1, 3, 2, 4],
            "11101": [3, 1, 4, 2],
            "11100": [3, 4, 1, 2],
            "11110": [4, 3, 2, 1],
            "11111": [4, 2, 3, 1],
            "11011": [2, 4, 1, 3],
            "11010": [2, 1, 4, 3],
            "10010": [1, 2, 4, 3],
            "10011": [1, 4, 2, 3],
            "10111": [4, 1, 3, 2],
            "10110": [4, 3, 1, 2],
            "10100": [3, 4, 2, 1],
            "10101": [3, 2, 4, 1],
            "10001": [2, 3, 1, 4],
            "10000": [2, 1, 3, 4],
            "01000": [1, 4, 3, 2],
            "01001": [1, 3, 4, 2],
            "01101": [3, 1, 2, 4],
            "01100": [3, 2, 1, 4],
            "01110": [2, 3, 4, 1],
            "01111": [2, 4, 3, 1],
            "01011": [4, 2, 1, 3],
            "01010": [4, 1, 2, 3],
        }
        a = dict[bitstring]
        s = [x - 1 for x in a]
        return s

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)
