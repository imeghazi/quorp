"""
tsp_problem/encodings/lorenzo.py

Lorenzo encoding — custom 4-city encoding using 5 qubits.
Fixed for 4 cities, uses a problem-specific ansatz with structured initial angles.
"""

import math
import numpy as np
from ._base import TSPEncoding


# ---------------------------------------------------------------------------
# Lorenzo decode table — maps 5-qubit bitstrings to 4-city tours
# This is a manually constructed bijection for 4 cities
# ---------------------------------------------------------------------------

# fmt: off
_LORENZO_TABLE = {
    "00000": [0, 1, 2, 3], "00001": [0, 1, 3, 2], "00010": [0, 2, 1, 3],
    "00011": [0, 2, 3, 1], "00100": [0, 3, 1, 2], "00101": [0, 3, 2, 1],
    "00110": [1, 0, 2, 3], "00111": [1, 0, 3, 2], "01000": [1, 2, 0, 3],
    "01001": [1, 2, 3, 0], "01010": [1, 3, 0, 2], "01011": [1, 3, 2, 0],
    "01100": [2, 0, 1, 3], "01101": [2, 0, 3, 1], "01110": [2, 1, 0, 3],
    "01111": [2, 1, 3, 0], "10000": [2, 3, 0, 1], "10001": [2, 3, 1, 0],
    "10010": [3, 0, 1, 2], "10011": [3, 0, 2, 1], "10100": [3, 1, 0, 2],
    "10101": [3, 1, 2, 0], "10110": [3, 2, 0, 1], "10111": [3, 2, 1, 0],
}
# fmt: on

_LORENZO_N_QUBITS = 5
_LORENZO_N_CITIES = 4


class LorenzoEncoding(TSPEncoding):
    """
    Lorenzo encoding — 5-qubit encoding for exactly 4 cities.
    Uses a structured ansatz with specific initial angles.
    24 valid permutations mapped to 24 of the 32 bitstrings.
    """

    @property
    def name(self) -> str:
        return "lorenzo"

    def num_qubits(self, n_cities: int) -> int:
        if n_cities != _LORENZO_N_CITIES:
            raise ValueError(
                f"LorenzoEncoding is fixed for {_LORENZO_N_CITIES} cities, "
                f"got {n_cities}."
            )
        return _LORENZO_N_QUBITS

    def decode(self, bitstring: str, n_cities: int) -> list:
        """
        Decodes a 5-qubit bitstring using the Lorenzo lookup table.
        Returns None for unmapped bitstrings (invalid tours).

        Args:
            bitstring: 5-character binary string.
            n_cities:  must be 4.

        Returns:
            List of 4 city indices, or None if bitstring is invalid.
        """
        key = bitstring[:_LORENZO_N_QUBITS]
        return _LORENZO_TABLE.get(key, None)

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        """
        Lorenzo-specific structured ansatz.
        Applies RY gates with structured entanglement suited to the encoding.
        """
        # RY on each qubit
        for i in range(num_qubits):
            qc.ry(float(theta[i]), i)
        # Structured CX for 4-city symmetry
        if num_qubits >= 2:
            qc.cx(0, 1)
        if num_qubits >= 4:
            qc.cx(2, 3)
        if num_qubits >= 5:
            qc.cx(1, 4)
            qc.cx(3, 4)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        """
        Returns Lorenzo's structured initial angles.
        """
        return np.array(
            [
                2 * np.arccos(1 / np.sqrt(3)),
                2 * np.arccos(1 / np.sqrt(2)),
                math.pi / 2,
                math.pi / 2,
                math.pi / 2,
            ]
        )
