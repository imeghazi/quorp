import hashlib
import math

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz

from ..kernels import random as kernel
from ._base import TSPEncoding


class RandomTSP(TSPEncoding):
    def __init__(self, n_cities, seed: int = 42):
        self._n_cities = n_cities
        self._n_fact = math.factorial(n_cities)
        self._num_q = self.num_qubits(n_cities)
        self._factorials = [math.factorial(i) for i in range(n_cities)]
        self._seed_bytes = seed.to_bytes(8, byteorder="little")

        bits = self._n_fact.bit_length()
        self._half_bits = (bits + 1) // 2
        self._mask = (1 << self._half_bits) - 1

    name = "random"

    @classmethod
    def create(cls, n_cities: int):
        return cls(n_cities)

    def num_qubits(self, n_cities):
        return math.ceil(math.log2(math.factorial(n_cities)))

    def _feistel_prp(self, index: int) -> int:
        byte_len = (self._half_bits + 7) // 8
        x = index
        while True:
            L = x >> self._half_bits
            R = x & self._mask

            for round_num in range(4):
                msg = (
                    self._seed_bytes
                    + R.to_bytes(byte_len, "little")
                    + bytes([round_num])
                )
                h = hashlib.blake2b(msg, digest_size=byte_len).digest()
                f_val = int.from_bytes(h, "little") & self._mask

                new_L = R
                new_R = L ^ f_val
                L, R = new_L, new_R

            x_mapped = (L << self._half_bits) | R
            if x_mapped < self._n_fact:
                return x_mapped
            x = x_mapped

    def decode(self, x_str, n_cities):
        x_int = int(x_str[::-1], 2)

        i_dans_le_pool = x_int % self._n_fact

        perm_index = self._feistel_prp(i_dans_le_pool)

        elements = list(range(n_cities))
        perm = []
        for i in range(n_cities - 1, -1, -1):
            f = self._factorials[i]
            idx = perm_index // f
            perm_index %= f
            perm.append(elements.pop(idx))

        return perm

    def _decode_batch(self, bits, n_cities: int):
        """decode_batch's kernel: kernels/random.py."""
        if n_cities != self._n_cities:
            raise ValueError(f"RandomTSP built for {self._n_cities} cities, not {n_cities}.")
        return kernel.decode(bits, n_cities, self._half_bits, self._n_fact, self._seed_bytes)

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)
