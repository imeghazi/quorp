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

    #: Short name, used in algorithm labels, output files and to build the
    #: encoding by name (TSPEncoding.from_name). Set by each subclass.
    name: str
    #: Other names from_name() accepts.
    aliases: tuple[str, ...] = ()

    _registry: dict[str, type["TSPEncoding"]] = {}

    def __init_subclass__(cls, **kwargs):
        """Register every subclass that defines a `name` under it (+ aliases)."""
        super().__init_subclass__(**kwargs)
        name = cls.__dict__.get("name")
        if isinstance(name, str):
            for key in (name, *cls.aliases):
                TSPEncoding._registry[key] = cls

    @classmethod
    def create(cls, n_cities: int) -> "TSPEncoding":
        """
        Build the encoding for an n-city instance. Override when the
        constructor needs n_cities (group-based encodings).
        """
        return cls()

    @staticmethod
    def from_name(name: str, n_cities: int) -> "TSPEncoding":
        """
        Encoding registered under `name` (e.g. "miller"), built for n_cities.

        Raises:
            ValueError: unknown name; the message lists the available ones.
        """
        try:
            cls = TSPEncoding._registry[name]
        except KeyError:
            raise ValueError(
                f"Unknown TSP encoding {name!r}. Available: {TSPEncoding.available()}"
            ) from None
        return cls.create(n_cities)

    @staticmethod
    def available() -> list[str]:
        """Names accepted by from_name()."""
        return sorted(TSPEncoding._registry)

    @abstractmethod
    def num_qubits(self, n_cities: int) -> int:
        """
        Returns the number of qubits needed to encode a TSP tour for n cities.

        Args:
            n_cities: number of cities in the TSP instance.

        Returns:
            Number of qubits.
        """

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
