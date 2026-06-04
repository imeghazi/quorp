"""
tsp_problem/encodings/group.py

Group code encoding for TSP 16.
Encodes a permutation of n cities using ceil(log2(n!)) qubits.
"""

import math, time
import pickle
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import numpy as np
from platformdirs import user_cache_path
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz
from sympy.combinatorics import Permutation, PermutationGroup
from sympy.combinatorics.named_groups import SymmetricGroup

from ._base import TSPEncoding

# n_col = 2_027_025, n_line = 10_321_920
# Format: [col_chunk_widths, line_chunk_widths] — bits per chunk
BIT_FORMAT: list[list[int]] = [
    [12, 4, 4, 2],
    [1, 2, 2, 1, 3, 3, 1, 2, 2, 3, 1, 4],
]
OFFSETS =[ 1, 1, 5, 1, 0, 0, 1, 0, 0, 3, 0, 1, 0, 1, 0, 0]

_GENERATORS = [
            Permutation([1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]),  # (0 1)
            Permutation([3, 2, 1, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]),  # (0 3)(1 2)
            Permutation([0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 12, 13, 14, 15]),  # (4 7)(5 6)
            Permutation([0, 1, 5, 4, 3, 2, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]),  # (2 5)(3 4)
            Permutation([0, 1, 2, 3, 4, 5, 9, 8, 7, 6, 10, 11, 12, 13, 14, 15]),  # (6 9)(7 8)
            Permutation([0, 1, 2, 3, 4, 5, 6, 7, 11, 10, 9, 8, 12, 13, 14, 15]),  # (8 11)(9 10)
            Permutation([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 12, 11, 10, 14, 15]),  # (10 13)(11 12)
            Permutation([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 14, 13, 12]),  # (12 15)(13 14)
        ]

SIZES = [n for chunk in BIT_FORMAT for n in chunk]



def _build_repr(n_bits: int, offset: int) -> dict[str, int]:
    """
    Build a Gray-code rank dict for `n_bits` bits, skipping `offset` entries.
    Iterates directly without materializing the full code list.
    """
    result = {}
    rank = 0
    for i in range(offset, 2**n_bits):
        gray = i ^ (i >> 1) 
        code = format(gray, f'0{n_bits}b')
        result[code] = rank
        rank += 1
    return result


class GroupEncoding(TSPEncoding):
    """
    Group-code encoding for the TSP on 16 cities.

    The 16! permutations are factored as a double-coset decomposition:
        col_group * row_coset_transversal
    Each factor is enumerated via truncated Gray-code dictionaries, giving a
    compact bitstring representation.

    Heavy class-level state is cached on disk and initialised lazily.
    """

    # Encoding constants (never change at runtime)
    _N_COL:   ClassVar[int]       = math.prod(2**n - o for n, o in zip(SIZES[:len(BIT_FORMAT[0])], OFFSETS))
    _N_LINE:  ClassVar[int]       = math.prod(2**n - o for n, o in zip(SIZES[len(BIT_FORMAT[0]):], OFFSETS[len(BIT_FORMAT[0]):]))
    _SIZES:   ClassVar[list[int]] = SIZES
    _OFFSETS: ClassVar[list[int]] = OFFSETS

    # Cache Configuration                                                
    _CACHE_DIR:  ClassVar[Path] = user_cache_path("quantum_or_problems")
    _CACHE_FILE: ClassVar[Path] = _CACHE_DIR / "group_encoding_cache_v1.pkl"
    
    
    _col: ClassVar[PermutationGroup | None] = None

    # Cached on disk — coset_transversal is expensive.
    _row_arrays:   ClassVar[np.ndarray | None]           = None
    _repr:         ClassVar[list[dict[str, int]] | None] = None
    _col_weights:  ClassVar[list[int] | None]            = None
    _line_weights: ClassVar[list[int] | None]            = None


    def __init__(self) -> None:
        if GroupEncoding._col is None:
            self._initialize_class_cache()

    @classmethod
    def _initialize_class_cache(cls) -> None:
        """
        Populate class-level state, using the on-disk cache when available.
 
        Split into two tiers:
          1. PermutationGroup (_col), always rebuilt from _GENERATORS (fast,
             not pickle-safe).
          2. Everything else, loaded from disk if present, otherwise computed
             and saved.
        """
        cls._col = PermutationGroup(*_GENERATORS)
 
        cls._CACHE_DIR.mkdir(parents=True, exist_ok=True)
 
        if cls._CACHE_FILE.exists():
            print(f"Loading group encoding cache from {cls._CACHE_FILE}…")
            try:
                with cls._CACHE_FILE.open("rb") as fh:
                    data = pickle.load(fh)
                cls._row_arrays   = data["row_arrays"]
                cls._repr         = data["repr"]
                cls._col_weights  = data["col_weights"]
                cls._line_weights = data["line_weights"]
                print("Cache loaded.")
                return
            except Exception as exc: 
                print(f"Cache unreadable ({exc}), recomputing...")
                cls._CACHE_FILE.unlink(missing_ok=True)
 
        print("Computing coset transversal (first run only)...")
        row_sym = SymmetricGroup(16).coset_transversal(cls._col)
 
        cls._row_arrays = np.array(
            [p.array_form for p in row_sym], dtype=np.int8
        )
 
        cls._repr = [
            _build_repr(n, off) for n, off in zip(cls._SIZES, cls._OFFSETS)
        ]
 
        n_col_chunks = len(BIT_FORMAT[0])
 
        col_weights: list[int] = []
        prod = 1
        for d in cls._repr[:n_col_chunks]:
            prod *= len(d)
            col_weights.append(cls._N_COL // prod)
        cls._col_weights = col_weights
 
        line_weights: list[int] = []
        prod = 1
        for d in cls._repr[n_col_chunks:]:
            prod *= len(d)
            line_weights.append(cls._N_LINE // prod)
        cls._line_weights = line_weights
 
        print(f"Saving cache to {cls._CACHE_FILE}…")
        with cls._CACHE_FILE.open("wb") as fh:
            pickle.dump(
                {
                    "row_arrays":   cls._row_arrays,
                    "repr":         cls._repr,
                    "col_weights":  cls._col_weights,
                    "line_weights": cls._line_weights,
                },
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        print("Done.")
 

    @property
    def name(self) -> str:
        return "group"

    def num_qubits(self, n_cities: int) -> int:
        return math.ceil(math.log2(math.factorial(n_cities)))

    def decode(self, bitstring: str, n_cities: int) -> list[int]:
        """
        Convert a bitstring to a city-visit permutation.
        """
        col_chunks  = BIT_FORMAT[0]
        line_chunks = BIT_FORMAT[1]
        repr_       = self._repr
        col_w       = self._col_weights
        line_w      = self._line_weights
        
        # --- column factor ---
        col_result = 0
        pos = 0
        for i, width in enumerate(col_chunks):
            col_result += repr_[i].get(bitstring[pos: pos + width], 0) * col_w[i]
            pos += width

        # --- line factor ---
        line_result = 0
        offset = len(col_chunks)
        for i, width in enumerate(line_chunks):
            line_result += repr_[offset + i].get(bitstring[pos: pos + width], 0) * line_w[i]
            pos += width
     
        line_perm = self._col.coset_unrank(line_result).array_form
        
        col_perm = self._row_arrays[col_result]
        
        return col_perm[line_perm].tolist()

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)