"""
tsp_problem/encodings/lehmer.py

Lehmer code (factorial number system) encoding for TSP.
Encodes a permutation of n cities using ceil(log2(n!)) qubits.
"""

import math
from functools import lru_cache

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz

from . import _numba_decode
from ._base import TSPEncoding


@lru_cache(maxsize=None)
def _factorials(n: int) -> tuple[int, ...]:
    """(0!, 1!, ..., n!)."""
    return tuple(math.factorial(i) for i in range(n + 1))


class LehmerEncoding(TSPEncoding):
    """
    Lehmer code encoding.

    Maps integers [0, n!-1] to permutations via the factorial number system.
    Uses ceil(log2(n!)) qubits — compact but not all bitstrings are valid tours.
    """

    name = "lehmer"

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
        factorials = _factorials(n_cities)
        rank = int(bitstring, 2) % factorials[n_cities]
        cities = list(range(n_cities))
        tour = []
        for i in range(n_cities, 0, -1):
            idx, rank = divmod(rank, factorials[i - 1])
            tour.append(cities.pop(idx))
        return tour

    supports_batch = True

    def decode_batch(self, bits, n_cities: int, xp=np):
        """
        decode() of every row of a (B, num_qubits) bit array at once, by a
        compiled loop over the rows (_numba_decode.lehmer); None without numba.
        """
        bits = self._batch_input(bits, n_cities)
        if bits is None:
            return None
        out = np.empty((len(bits), n_cities), dtype=np.int64)
        _numba_decode.lehmer(
            bits, n_cities, _numba_decode.n_limbs(bits.shape[1]),
            _numba_decode.radix_groups(range(2, n_cities + 1)), out,
        )
        return out

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)
