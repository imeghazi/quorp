"""
tsp_problem/encodings/_base.py

Base class for TSP encodings.
An encoding defines how a TSP permutation is mapped to/from a qubit register.
"""

import functools
from abc import ABC, abstractmethod

import numpy as np

_MISS = object()


def _with_decode_cache(decode):
    """
    Wrap an encoding's decode with a per-instance bitstring -> tour cache.

    Decoding is a pure function of (bitstring, n_cities), and once the
    sampled distribution concentrates most shots repeat a bitstring already
    decoded. The cache holds at most `decode_cache_size` tours per n_cities
    (cleared when full); 0 disables it. Callers always get a fresh list.
    """

    @functools.wraps(decode)
    def cached_decode(self, bitstring, n_cities):
        size = self.decode_cache_size
        if not size:
            return decode(self, bitstring, n_cities)
        caches = self.__dict__.get("_decode_caches")
        if caches is None:
            caches = self.__dict__["_decode_caches"] = {}
        cache = caches.get(n_cities)
        if cache is None:
            cache = caches[n_cities] = {}
        hit = cache.get(bitstring, _MISS)
        if hit is not _MISS:
            return None if hit is None else list(hit)
        tour = decode(self, bitstring, n_cities)
        if len(cache) >= size:
            cache.clear()
        cache[bitstring] = None if tour is None else tuple(tour)
        return tour

    cached_decode._decode_cache_wrapper = True
    return cached_decode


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

    #: Max tours kept by the decode cache, per number of cities (0: no cache).
    #: About 1 KB per entry at 50 cities.
    decode_cache_size: int = 100_000

    _registry: dict[str, type["TSPEncoding"]] = {}

    def __init_subclass__(cls, **kwargs):
        """Register every subclass that defines a `name` under it (+ aliases),
        and give its decode the bitstring -> tour cache."""
        super().__init_subclass__(**kwargs)
        decode = cls.__dict__.get("decode")
        if callable(decode) and not getattr(decode, "_decode_cache_wrapper", False):
            cls.decode = _with_decode_cache(decode)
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

    #: True when decode_batch is implemented (vectorized decoding of many
    #: bitstrings at once); otherwise callers decode the rows one by one.
    supports_batch: bool = False

    def decode_batch(self, bits, n_cities: int, xp=np):
        """
        Vectorized decode of many bitstrings at once (optional).

        Args:
            bits:     (B, num_qubits) uint8 array, bits[:, j] = bitstring[j]
                      (qubit j, the most significant bit first, as in the
                      measured strings).
            n_cities: number of cities.
            xp:       array namespace (numpy, or cupy on a GPU).

        Returns:
            (B, n_cities) integer array of tours, row b equal to
            decode(bitstring of row b), or None when the encoding has no
            vectorized decoder (supports_batch False): decode the rows one by
            one then (see TSPProblem.costs_from_bits).
        """
        return None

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
