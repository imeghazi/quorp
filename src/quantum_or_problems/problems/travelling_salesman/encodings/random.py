import hashlib
import math

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz

from . import _numba_decode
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

    supports_batch = True

    def decode_batch(self, bits, n_cities: int, xp=np):
        """
        decode() of every row of a (B, num_qubits) bit array at once, by a
        compiled loop over the rows (_numba_decode.random_tsp); None without numba.
        """
        if n_cities != self._n_cities:
            raise ValueError(f"RandomTSP built for {self._n_cities} cities, not {n_cities}.")
        bits = self._batch_input(bits, n_cities)
        if bits is None:
            return None
        L = _numba_decode.n_limbs(2 * self._half_bits)
        out = np.empty((len(bits), n_cities), dtype=np.int64)
        _numba_decode.random_tsp(
            bits, n_cities, L, _numba_decode.radix_groups(range(2, n_cities + 1)), self._half_bits,
            _numba_decode.int_to_limbs(self._n_fact, L),
            np.frombuffer(self._seed_bytes, dtype=np.uint8), out,
        )
        return out

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)
