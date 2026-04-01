"""
tsp_problem/encodings/_base.py

Base class for TSP encodings.
An encoding defines how a TSP permutation is mapped to/from a qubit register.
"""

from abc import ABC, abstractmethod
import numpy as np


class TSPEncoding(ABC):
    """
    Abstract base for TSP encodings.

    Each encoding handles:
        - how many qubits are needed for n cities
        - how to decode a bitstring into a city permutation
        - which ansatz circuit to use
        - initial parameter values
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short name used in output files and display."""
        pass

    @abstractmethod
    def num_qubits(self, n_cities: int) -> int:
        """
        Returns the number of qubits needed to encode a TSP tour for n cities.

        Args:
            n_cities: number of cities in the TSP instance.

        Returns:
            Number of qubits.
        """
        pass

    @abstractmethod
    def decode(self, bitstring: str, n_cities: int) -> list:
        """
        Decodes a bitstring into a city permutation (tour).

        Args:
            bitstring: binary string from measurement.
            n_cities:  number of cities.

        Returns:
            List of city indices representing the tour order.
            Invalid encodings may return None or a repeated-city list.
        """
        pass

    @abstractmethod
    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        """
        Applies the parameterised ansatz circuit in place.

        Args:
            qc:         QCircuit to append gates to.
            theta:      parameter array.
            num_qubits: number of qubits.
            p:          number of layers.
        """
        pass

    @abstractmethod
    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        """
        Returns sensible initial parameter values for the optimizer.

        Args:
            n_cities: number of cities.
            p:        number of ansatz layers.

        Returns:
            numpy array of initial theta values.
        """
        pass
