"""
tsp_problem/encodings/_base.py

Base class for TSP encodings.
An encoding defines how a TSP permutation is mapped to/from a qubit register.
"""

import functools
from abc import ABC, abstractmethod
from typing import final

import numpy as np

from .. import _numba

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

    #: Decoding modes the encoding supports. "classical": the encoding's
    #: qubits are measured and decoded by decode(). "quantum": the decoding
    #: is a circuit appended to the ansatz and what is measured is already
    #: the tour (see Miller94Encoding). Chosen by from_name(..., decoding=).
    decodings: tuple[str, ...] = ("classical",)
    #: The decoding mode of this instance (one of `decodings`). Set it before
    #: the first decode (the decode cache does not depend on it).
    decoding: str = "classical"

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
    def from_name(name: str, n_cities: int, decoding: str | None = None) -> "TSPEncoding":
        """
        Encoding registered under `name` (e.g. "miller"), built for n_cities.

        Args:
            name:     encoding name or alias, optionally with its decoding
                      mode after a colon ("miller94:quantum").
            n_cities: number of cities.
            decoding: decoding mode (see `decodings`); overrides the one in
                      `name`. Default: "classical".

        Raises:
            ValueError: unknown name (the message lists the available ones),
                        or a decoding mode the encoding does not support.
        """
        name, _, in_name = name.partition(":")
        decoding = decoding or in_name or "classical"
        try:
            cls = TSPEncoding._registry[name]
        except KeyError:
            raise ValueError(
                f"Unknown TSP encoding {name!r}. Available: {TSPEncoding.available()}"
            ) from None
        if decoding not in cls.decodings:
            raise ValueError(
                f"TSP encoding {cls.name!r} supports the decodings {list(cls.decodings)}, "
                f"not {decoding!r}."
            )
        encoding = cls.create(n_cities)
        encoding.decoding = decoding
        return encoding

    @property
    def label(self) -> str:
        """`name`, with the decoding mode when not classical ("miller94:quantum"):
        from_name(label) builds the same encoding."""
        return self.name if self.decoding == "classical" else f"{self.name}:{self.decoding}"

    def num_measured_qubits(self, n_cities: int) -> int:
        """
        Qubits measured, the first ones of the circuit: what decode() and
        decode_batch() read. Default: all of them (num_qubits).
        """
        return self.num_qubits(n_cities)

    def cost_hamiltonian(self, distance_matrix, num_qubits: int) -> list | None:
        """
        The tour cost as [(coef, pauli_str)] on the measured qubits (strings
        of length num_qubits), when the encoding has one; None otherwise
        (the cost is computed classically from the decoded tours).
        """
        return None

    @staticmethod
    def available(include_aliases: bool = False) -> list[str]:
        """Encoding names (from_name() also accepts their aliases, e.g.
        "graytrotter" for "gray_trotter", listed with include_aliases)."""
        if include_aliases:
            return sorted(TSPEncoding._registry)
        return sorted({cls.name for cls in TSPEncoding._registry.values()})

    @staticmethod
    def resolve_names(names) -> list[str]:
        """
        Canonical encoding names of `names`, in order, without duplicates:
        aliases are replaced by their encoding's name, and "all" by every
        encoding (available()).

        Raises:
            ValueError: unknown name; the message lists the available ones.
        """
        if isinstance(names, str):
            names = [names]
        resolved = []
        for name in names:
            if name == "all":
                resolved += TSPEncoding.available()
            elif name in TSPEncoding._registry:
                resolved.append(TSPEncoding._registry[name].name)
            else:
                raise ValueError(
                    f"Unknown TSP encoding {name!r}. Available: {TSPEncoding.available()} or 'all'."
                )
        return list(dict.fromkeys(resolved))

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

    @property
    def supports_batch(self) -> bool:
        """True when the encoding has a compiled batch decoder (_decode_batch)."""
        return type(self)._decode_batch is not TSPEncoding._decode_batch

    @final
    def decode_batch(self, bits, n_cities: int):
        """
        decode() of every row of a bit array at once, by the encoding's
        compiled kernel (kernels/<encoding>.py, numba, extra "fast").

        Args:
            bits:     (B, num_measured_qubits) uint8 array, bits[:, j] = bitstring[j]
                      (qubit j, the most significant bit first, as in the
                      measured strings).
            n_cities: number of cities.

        Returns:
            (B, n_cities) int64 array of 0-indexed tours, row b equal to
            decode(bitstring of row b); or None when the encoding has no
            kernel (one-hot) or numba is missing: decode the rows one by
            one then (see TSPProblem.costs_from_bits).

        Raises:
            ValueError: bits not of shape (B, num_measured_qubits(n_cities)).
        """
        expected = self.num_measured_qubits(n_cities)
        if bits.ndim != 2 or bits.shape[1] != expected:
            raise ValueError(
                f"{self.name} for N={n_cities} expects (B, {expected}) bits, got {tuple(bits.shape)}."
            )
        if not self.supports_batch or not _numba.AVAILABLE:
            return None
        return self._decode_batch(np.ascontiguousarray(bits, dtype=np.uint8), n_cities)

    def _decode_batch(self, bits: np.ndarray, n_cities: int) -> np.ndarray:
        """
        The kernel call of decode_batch: bits already checked, contiguous
        uint8, numba available. Encodings with a kernel override it.
        """
        raise NotImplementedError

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
