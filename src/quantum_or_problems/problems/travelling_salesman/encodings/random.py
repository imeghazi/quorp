import math

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz

from ._base import TSPEncoding


class RandomTSP(TSPEncoding):
    def __init__(self, n_cities):
        self.table = self.create_table(n_cities)

    @property
    def name(self) -> str:
        return "random"

    def num_qubits(self, n_cities):
        return math.ceil(math.log2(math.factorial(n_cities)))

    def create_table(self, n_cities):
        import itertools

        num_q = self.num_qubits(n_cities)
        permutations = list(itertools.permutations([i for i in range(n_cities)]))
        tab = {}

        for i in range(2**num_q):
            new_element = permutations[np.random.randint(0, len(permutations))]
            tab[f"{i:0{num_q}b}"[::-1]] = list(new_element)
            permutations.remove(new_element)
            if len(permutations) == 0:
                permutations = list(
                    itertools.permutations([i for i in range(n_cities)])
                )

        return tab

    def decode(self, x_str, n_cities):
        return self.table[x_str]

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)
