"""
tsp_problem/encodings/group.py

Group code encoding for TSP 16.
Encodes a permutation of n cities using ceil(log2(n!)) qubits.
"""

import math
import pickle
from pathlib import Path
from typing import ClassVar

import numpy as np
from platformdirs import user_cache_path
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz
from sympy.combinatorics import Permutation, PermutationGroup
from sympy.combinatorics.named_groups import SymmetricGroup

from ._base import TSPEncoding


def _build_repr(n_bits: int, offset: int) -> dict[str, int]:
    """
    Build a Gray-code rank dict for `n_bits` bits, skipping `offset` entries.
    Iterates directly without materializing the full code list.
    """
    result = {}
    rank = 0
    for i in range(offset, 2**n_bits):
        gray = i ^ (i >> 1)
        code = format(gray, f"0{n_bits}b")
        result[code] = rank
        rank += 1
    return result


class GroupEncoding(TSPEncoding):
    """
    Group-code encoding for the TSP on n cities.

    The n! permutations are factored as a double-coset decomposition:
        col_group * row_coset_transversal
    Each factor is enumerated via truncated Gray-code dictionaries, giving a
    compact bitstring representation.

    Heavy state is cached on disk and initialised lazily.
    """

    # Cache Configuration
    _CACHE_DIR: ClassVar[Path] = user_cache_path("quantum_or_problems")

    def __init__(self, n_cities):
        # Encoding constants (never change at runtime)
        self.n_cities = n_cities
        self._cache_file = self._CACHE_DIR / f"group_encoding_cache_{n_cities}_v1.pkl"

        if n_cities == 8:
            self._bit_format: list[list[int]] = [
                [3, 4],
                [1, 2, 2, 1, 3],  # [[col],[line]],
            ]

            self._offsets = [1, 1, 0, 0, 1, 0, 0]
            self._generators = [
                Permutation([3, 2, 1, 0, 4, 5, 6, 7]),  # (1 4)(2 3)
                Permutation([1, 0, 2, 3, 4, 5, 6, 7]),  # (1 2)
                Permutation([0, 1, 2, 3, 7, 6, 5, 4]),  # (5 8)(6 7)
                Permutation([0, 1, 2, 3, 5, 4, 6, 7]),  # (5 6)
                Permutation([0, 1, 5, 4, 3, 2, 6, 7]),  # (3 6)(4 5)
                Permutation([0, 1, 3, 2, 4, 5, 6, 7]),  # (3 4)
            ]
        elif n_cities == 16:
            # n_col = 2_027_025, n_line = 10_321_920
            # Format: [col_chunk_widths, line_chunk_widths] — bits per chunk
            self._bit_format: list[list[int]] = [
                [12, 4, 4, 2],
                [1, 2, 2, 1, 3, 3, 1, 2, 2, 3, 1, 4],
            ]
            self._offsets = [1, 1, 5, 1, 0, 0, 1, 0, 0, 3, 0, 1, 0, 1, 0, 0]

            self._generators = [
                Permutation(
                    [1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
                ),  # (0 1)
                Permutation(
                    [3, 2, 1, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
                ),  # (0 3)(1 2)
                Permutation(
                    [0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 12, 13, 14, 15]
                ),  # (4 7)(5 6)
                Permutation(
                    [0, 1, 5, 4, 3, 2, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
                ),  # (2 5)(3 4)
                Permutation(
                    [0, 1, 2, 3, 4, 5, 9, 8, 7, 6, 10, 11, 12, 13, 14, 15]
                ),  # (6 9)(7 8)
                Permutation(
                    [0, 1, 2, 3, 4, 5, 6, 7, 11, 10, 9, 8, 12, 13, 14, 15]
                ),  # (8 11)(9 10)
                Permutation(
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 12, 11, 10, 14, 15]
                ),  # (10 13)(11 12)
                Permutation(
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 14, 13, 12]
                ),  # (12 15)(13 14)
            ]
        else:
            raise TypeError(f"Encoding not defined for {n_cities} cities.")
        self._sizes = [n for chunk in self._bit_format for n in chunk]
        self._n_col = math.prod(
            2**n - o
            for n, o in zip(self._sizes[: len(self._bit_format[0])], self._offsets)
        )
        self._n_line = math.prod(
            2**n - o
            for n, o in zip(
                self._sizes[len(self._bit_format[0]) :],
                self._offsets[len(self._bit_format[0]) :],
            )
        )

        self._col: ClassVar[PermutationGroup | None] = None

        # Cached on disk — coset_transversal is expensive.
        self._row_arrays: ClassVar[np.ndarray | None] = None
        self._repr: ClassVar[list[dict[str, int]] | None] = None
        self._col_weights: ClassVar[list[int] | None] = None
        self._line_weights: ClassVar[list[int] | None] = None
        if self._col is None:
            self._initialize_cache()

    def _initialize_cache(self) -> None:
        """
        Populate class-level state, using the on-disk cache when available.

        Split into two tiers:
          1. PermutationGroup (_col), always rebuilt from _GENERATORS (fast,
             not pickle-safe).
          2. Everything else, loaded from disk if present, otherwise computed
             and saved.
        """
        self._col = PermutationGroup(self._generators)

        self._CACHE_DIR.mkdir(parents=True, exist_ok=True)

        if self._cache_file.exists():
            print(f"Loading group encoding cache from {self._cache_file}…")
            try:
                with self._cache_file.open("rb") as fh:
                    data = pickle.load(fh)
                self._row_arrays = data["row_arrays"]
                self._repr = data["repr"]
                self._col_weights = data["col_weights"]
                self._line_weights = data["line_weights"]
                print("Cache loaded.")
                return
            except Exception as exc:
                print(f"Cache unreadable ({exc}), recomputing...")
                self._cache_file.unlink(missing_ok=True)

        print("Computing coset transversal (first run only)...")
        row_sym = SymmetricGroup(self.n_cities).coset_transversal(self._col)

        self._row_arrays = np.array([p.array_form for p in row_sym], dtype=np.int8)

        self._repr = [_build_repr(n, off) for n, off in zip(self._sizes, self._offsets)]

        n_col_chunks = len(self._bit_format[0])

        col_weights: list[int] = []
        prod = 1
        for d in self._repr[:n_col_chunks]:
            prod *= len(d)
            col_weights.append(self._n_col // prod)
        self._col_weights = col_weights

        line_weights: list[int] = []
        prod = 1
        for d in self._repr[n_col_chunks:]:
            prod *= len(d)
            line_weights.append(self._n_line // prod)
        self._line_weights = line_weights

        print(f"Saving cache to {self._cache_file}…")
        with self._cache_file.open("wb") as fh:
            pickle.dump(
                {
                    "row_arrays": self._row_arrays,
                    "repr": self._repr,
                    "col_weights": self._col_weights,
                    "line_weights": self._line_weights,
                },
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        print("Done.")

    @property
    def name(self) -> str:
        return "group"

    def num_qubits(self, n_cities: int) -> int:
        return sum(self._sizes)

    def decode(self, bitstring: str, n_cities: int) -> list[int]:
        """
        Convert a bitstring to a city-visit permutation.
        """
        col_chunks = self._bit_format[0]
        line_chunks = self._bit_format[1]
        repr_ = self._repr
        col_w = self._col_weights
        line_w = self._line_weights

        # --- column factor ---
        col_result = 0
        pos = 0
        for i, width in enumerate(col_chunks):
            col_result += repr_[i].get(bitstring[pos : pos + width], 0) * col_w[i]
            pos += width

        # --- line factor ---
        line_result = 0
        offset = len(col_chunks)
        for i, width in enumerate(line_chunks):
            line_result += (
                repr_[offset + i].get(bitstring[pos : pos + width], 0) * line_w[i]
            )
            pos += width

        line_perm = self._col.coset_unrank(line_result).array_form

        col_perm = self._row_arrays[col_result]
        # a checker pour 3 termes si ça fonctionne toujours lors de la génératilisation
        return col_perm[line_perm].tolist()

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)
