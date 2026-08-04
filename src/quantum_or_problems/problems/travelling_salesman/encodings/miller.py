"""
tsp_problem/encodings/miller.py

Miller et al. Encoding for TSP.
Uses a bounded-dilation mapping from an hypercube to a permutation graph
to guarantee that a 1-bit flip results in a strictly bounded number of
transpositions in the TSP path, smoothing the optimization landscape.
"""

import math

import numpy as np
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz

from ._base import TSPEncoding


class MillerEncoding(TSPEncoding):
    """
    Miller et al. encoding.

    Maps a D-dimensional hypercube into a permutation space using the
    recursive suffix-and-base construction to guarantee O(1) dilation.
    """

    @property
    def name(self) -> str:
        return "miller"

    def num_qubits(self, n_cities: int) -> int:
        """
        Returns exactly the number of qubits the recursive Miller algorithm
        needs and is capable of decoding. No ghost qubits.
        """
        _, d_exact = self._plan_miller_steps(n_cities)
        return d_exact

    def decode(self, bitstring: str, n_cities: int) -> list:
        """
        Decodes the bitstring into a TSP permutation using pure recursive Miller mapping.
        """
        steps, expected_bits = self._plan_miller_steps(n_cities)

        if len(bitstring) != expected_bits:
            raise ValueError(
                f"L'encodage de Miller pour N={n_cities} attend exactement {expected_bits} bits, reçu {len(bitstring)}."
            )

        # Décodage récursif 1-indexé
        tour_1_indexed = self._decode_recursive(bitstring, n_cities, steps)

        # Retour en 0-indexé pour compatibilité avec le reste du framework
        return [city - 1 for city in tour_1_indexed]

    def ansatz(self, qc, theta: np.ndarray, num_qubits: int, p: int) -> None:
        """
        Applies the standard Ry brickwork ansatz.
        """
        ry_brickwork_ansatz(qc, theta, num_qubits, p)

    def initial_params(self, n_cities: int, p: int) -> np.ndarray:
        n = self.num_qubits(n_cities)
        return np.full(n * p, math.pi / 2)

    # ==========================================
    # INTERNAL METHODS FOR MILLER MAPPING
    # ==========================================

    def _plan_miller_steps(self, N: int):
        """
        Dynamic programming to find the exact sequence of (k, p, r) parameters
        and the exact maximum hypercube dimension it can construct.
        """
        dp = {2: (1, []), 3: (2, [])}

        for n_target in range(4, N + 1):
            best_bits = -1
            best_steps = []

            for n_prev in range(2, n_target):
                k = n_target - n_prev
                if k < 2:
                    continue

                r = 1
                max_val = (n_prev + 1) / (1 + r / k)
                p = int(math.log2(max_val)) if max_val >= 2 else 1

                bits_added = k * p + r

                if n_prev in dp:
                    prev_bits, prev_steps = dp[n_prev]
                    total_bits = prev_bits + bits_added

                    if total_bits > best_bits:
                        best_bits = total_bits
                        best_steps = prev_steps + [(k, p, r)]

            if best_bits > -1:
                dp[n_target] = (best_bits, best_steps)

        return dp[N][1], dp[N][0]

    def _decode_recursive(self, bitstring: str, n_current: int, steps: list) -> list:
        """
        Recursive application of Lemma 4 mapping an hypercube to the permutation graph.
        """
        # Base cases
        if not steps:
            if n_current == 2:
                return [1, 2] if bitstring == "0" else [2, 1]
            elif n_current == 3:
                # Map 2 bits to 4 permutations of length 3
                mapping = {
                    "00": [1, 2, 3],
                    "01": [2, 1, 3],
                    "10": [3, 2, 1],
                    "11": [2, 3, 1],
                }
                return mapping.get(bitstring, [1, 2, 3])

        k, p, r = steps[-1]
        bits_needed = k * p + r

        base_bits = bitstring[:-bits_needed]
        suffix_bits = bitstring[-bits_needed:]

        n_prev = n_current - k
        g_z = self._decode_recursive(base_bits, n_prev, steps[:-1])

        # Shift base elements
        g_prime = [val + k for val in g_z]
        I_0 = list(range(1, k + 1))
        s_z = g_prime + I_0

        # Generate suffix and map
        I = self._decode_hypercube_suffix(suffix_bits, k, p, n_current)
        alpha_I = self._build_alpha_mapping(I, k, n_current)

        return [alpha_I.get(val, val) for val in s_z]

    def _decode_hypercube_suffix(self, x_bin: str, k: int, p: int, N: int) -> list:
        """Parses suffix bits into a bounded-dilation sequence."""
        r = 1
        c = []
        idx = 0
        for _ in range(k - r):
            c.append(1 + int(x_bin[idx : idx + p], 2))
            idx += p
        for _ in range(r):
            c.append(1 + int(x_bin[idx : idx + p + 1], 2))
            idx += p + 1

        def M(t, k, p):
            return (2**p) + math.ceil(t * (2**p) / k)

        large_val = c[-1]

        i_1 = (
            0
            if 1 <= large_val < M(1, k, p)
            else next(
                t
                for t in range(1, k)
                if M(t, k, p)
                <= large_val
                < (M(t + 1, k, p) if t < k - 1 else (2 ** (p + 1)) + 1)
            )
        )

        g = [0] * k
        for i in range(k):
            if i_1 == 0:
                symb = ("s", i + 1) if i < k - 1 else ("z", 1, 0)
            else:
                if i == i_1 - 1:
                    symb = ("z", 1, i_1)
                elif i == k - 1:
                    symb = ("s", i_1)
                else:
                    symb = ("s", i + 1)

            if symb[0] == "s":
                g[i] = c[symb[1] - 1]
            elif symb[0] == "z":
                d_val = symb[2]
                g[i] = (
                    large_val if d_val == 0 else large_val - M(d_val, k, p) + M(0, k, p)
                )

        f = []
        seen = set()
        for val in g:
            if val not in seen and val <= N:
                f.append(val)
                seen.add(val)
            else:
                f.append(None)

        available_cities = [city for city in range(1, N + 1) if city not in seen]
        for i in range(len(f)):
            if f[i] is None:
                new_city = available_cities.pop(0)
                f[i] = new_city
                seen.add(new_city)

        return f

    def _build_alpha_mapping(self, I: list, k: int, N: int) -> dict:
        """Closes the cycles of the permutation graph to ensure a perfect bijection."""
        alpha_I = {}
        for r in range(1, k + 1):
            alpha_I[r] = I[r - 1]

        I_set = set(I)
        for r in range(1, N + 1):
            if r not in I_set and r not in range(1, k + 1):
                alpha_I[r] = r

        sources = set(alpha_I.keys())
        targets = set(alpha_I.values())
        initials = sources - targets

        for init in initials:
            curr = init
            while curr in alpha_I:
                curr = alpha_I[curr]
            term = curr
            alpha_I[term] = init

        return alpha_I
