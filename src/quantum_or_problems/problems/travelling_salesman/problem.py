"""
tsp_problem/problem.py

Travelling Salesman Problem encoded for quantum solving with FVQE.

Supports multiple encodings (Lehmer, Gray-Trotter, Lorenzo) as injectable
strategies, and loading instances from random generation or TSPLIB files.

Exact solver uses python_tsp (dynamic programming) as ground truth.
"""

from __future__ import annotations

import os
import warnings
from typing import TYPE_CHECKING

import numpy as np
from quantum_or_lib.converters.ising import ising_to_pauli_strings, qubo_to_ising
from quantum_or_lib.core.mixins.fvqe import FVQEMixin
from quantum_or_lib.core.mixins.ilp import ILPMixin
from quantum_or_lib.core.mixins.qaoa import QAOAMixin
from quantum_or_lib.core.problem import QuantumOptimizationProblem

from quantum_or_problems._optional import require

from . import _numba
from .kernels.tour_costs import tour_costs as _tour_costs_kernel
from .encodings._base import TSPEncoding
from .encodings.one_hot import OneHotEncoding
from .encodings.one_hot_fixed import OneHotFixedEncoding
from .random_optima import random_optimum
from .tsplib_optima import tsplib_optimum

if TYPE_CHECKING:
    import networkx as nx


class TSPProblem(QuantumOptimizationProblem, QAOAMixin, FVQEMixin, ILPMixin):
    """
    Travelling Salesman Problem.

    The encoding strategy is injectable — swap encodings without changing
    the problem definition. Each encoding determines the qubit count,
    decode function, ansatz, and initial parameters.

    Exact solution via python_tsp dynamic programming.
    """

    def __init__(
        self,
        distance_matrix: np.ndarray,
        encoding: TSPEncoding = None,
        name: str = "TSP",
        instance_id: str | None = None,
    ):
        """
        Args:
            distance_matrix: square numpy array of inter-city distances.
                             Shape (n, n), symmetric, zero diagonal.
            encoding:        TSPEncoding instance. Defaults to OneHotEncoding.
            name:            display name for this instance.

        Raises:
            ValueError: if distance_matrix is not square.
            ValueError: if n_cities < 3.
        """
        if (
            distance_matrix.ndim != 2
            or distance_matrix.shape[0] != distance_matrix.shape[1]
        ):
            raise ValueError("distance_matrix must be a square 2D numpy array.")
        n = distance_matrix.shape[0]
        if n < 3:
            raise ValueError(f"TSP requires at least 3 cities, got {n}.")

        encoding = encoding or OneHotEncoding()
        super().__init__(name=f"TSP-{encoding.label}", instance_id=instance_id)
        self.distance_matrix = distance_matrix
        self.n_cities = n
        self.encoding = encoding
        # Optimum known without computing it (e.g. a TSPLIB .opt.tour file):
        # {"solution": tour, "cost": ..., "source": ...} or None.
        self.known_optimum = None

    #####################################################################################
    # QuantumOptimizationProblem interface
    @property
    def num_decision_variables(self) -> int:
        return self.n_cities

    @property
    def num_qubits(self) -> int:
        return self.encoding.num_qubits(self.n_cities)

    @property
    def num_decision_qubits(self) -> int:
        # The measured qubits: all of them, except for an encoding decoded in
        # the circuit (only its output, e.g. miller94's position registers).
        return self.encoding.num_measured_qubits(self.n_cities)

    def get_ancillas(self) -> list:
        return []

    #####################################################################################
    # FVQEMixin interface

    def get_hamiltonian(self) -> list:
        """
        TSP cost Hamiltonian as (coefficient, pauli_str) list, when the
        encoding has one (encoding.cost_hamiltonian, e.g. the HOBO of
        miller94 decoded in the circuit), used by VQE(estimation="exact").
        Sampling algorithms (VQE by default, FVQE, CVaR-VQE) cost the
        decoded tours classically instead.

        Returns:
            The encoding's cost Hamiltonian, else an empty list.
        """
        return self.encoding.cost_hamiltonian(self.distance_matrix, self.num_qubits) or []

    def get_filter_order(self) -> int:
        return 1

    def get_ansatz_parameters(self) -> dict:
        return {"initial_params": self.encoding.initial_params(self.n_cities, p=1)}

    def get_ansatz(
        self,
    ):
        return self.encoding.ansatz

    def get_initial_params(self, p):
        return self.encoding.initial_params(self.n_cities, p)

    #####################################################################################
    # QAOAMixin interface

    def get_cost_hamiltonian(self) -> list:
        """
        TSP cost Hamiltonian for QAOA, for the one_hot encoding (n² qubits,
        below) or the one_hot_fixed encoding ((n-1)² qubits, city 0 fixed at
        position 0, see _fixed_cost_hamiltonian).

        Raises:
            ValueError: for any other encoding (QAOA needs a one-hot one).
        """
        if isinstance(self.encoding, OneHotFixedEncoding):
            return self._fixed_cost_hamiltonian()
        if not isinstance(self.encoding, OneHotEncoding):
            raise ValueError(
                f"QAOA needs the one_hot or one_hot_fixed encoding, got {self.encoding.name}."
            )
        return self._one_hot_cost_hamiltonian()

    def _fixed_cost_hamiltonian(self) -> list:
        """
        Cost Hamiltonian on x_{c,t} (c, t in 1..n-1, city 0 at position 0):
        tour length + A * (one position per city + one city per position),
        A = max distance * n (as for one_hot). Built as a QUBO, then Ising.
        """
        n, enc = self.n_cities, self.encoding
        d = np.asarray(self.distance_matrix, dtype=float)
        q = lambda c, t: enc.qubit(c, t, n)  # noqa: E731
        qubo: dict = {}

        def add(u, v, w):
            key = (min(u, v), max(u, v))
            qubo[key] = qubo.get(key, 0.0) + w

        for c in range(1, n):
            add(q(c, 1), q(c, 1), d[0][c])  # 0 -> c at position 1
            add(q(c, n - 1), q(c, n - 1), d[c][0])  # c at the last position -> 0
            for c2 in range(1, n):
                if c2 != c:
                    for t in range(1, n - 1):
                        add(q(c, t), q(c2, t + 1), d[c][c2])
        A = float(d.max() * n)
        offset = 0.0
        groups = [[q(c, t) for t in range(1, n)] for c in range(1, n)]
        groups += [[q(c, t) for c in range(1, n)] for t in range(1, n)]
        for g in groups:  # A (sum_g x - 1)^2 = A (1 - sum x + 2 sum_{i<j} x_i x_j)
            offset += A
            for i, u in enumerate(g):
                add(u, u, -A)
                for v in g[i + 1 :]:
                    add(u, v, 2 * A)
        ising_offset, h, J = qubo_to_ising(qubo)
        self._energy_offset = offset + ising_offset
        return ising_to_pauli_strings(h, J, self.num_qubits)

    def get_mixer_hamiltonian(self) -> list:
        """
        one_hot_fixed: XY ring mixer on each position register (keeps one
        city per position, Hadfield et al. 2019). one_hot: the X mixer.
        """
        if not isinstance(self.encoding, OneHotFixedEncoding):
            return super().get_mixer_hamiltonian()
        from quantum_or_lib.primitives.mixers import xy_mixer

        n, enc = self.n_cities, self.encoding
        return [
            term
            for t in range(1, n)
            for term in xy_mixer(self.num_qubits, [enc.qubit(c, t, n) for c in range(1, n)], topology="ring")
        ]

    def get_qaoa_state_preparation(self):
        """
        one_hot_fixed: the valid tour 0, 1, ..., n-1 (city c at position c),
        so the XY mixer explores tours. one_hot: the uniform superposition.
        """
        if not isinstance(self.encoding, OneHotFixedEncoding):
            return super().get_qaoa_state_preparation()
        from quantum_or_lib.core.circuit import QCircuit

        qc = QCircuit(self.num_qubits, name="StatePrep-QAOA-XY")
        for c in range(1, self.n_cities):
            qc.x(self.encoding.qubit(c, c, self.n_cities))
        return qc

    def _one_hot_cost_hamiltonian(self) -> list:
        """
        TSP cost Hamiltonian for QAOA using one-hot encoding.

        Qubit ordering: x_{city, time} → qubit index = city * n + time
        Total qubits: n_cities²

        H = A * H_constraints + B * H_distances
        - H_constraints: penalises rows/cols != 1 (one city per time, one time per city)
        - H_distances: encodes edge costs between consecutive time steps

        Returns:
            List of (coefficient, pauli_string) tuples.
        """
        pyqubo = require(
            "pyqubo", "vqa", feature="TSPProblem.get_cost_hamiltonian (QAOA)"
        )
        Array, Constraint = pyqubo.Array, pyqubo.Constraint
        n = self.n_cities
        num_q = n**2

        x = Array.create("x", shape=(n, n), vartype="BINARY")
        cost = 0.0
        for i in range(n):
            for j in range(n):
                if i != j:
                    d = float(self.distance_matrix[i][j])
                    for t in range(n):
                        cost += d * x[i, t] * x[j, (t + 1) % n]

        time_constraints = sum(
            Constraint((sum(x[i, t] for i in range(n)) - 1) ** 2, label=f"t_{t}")
            for t in range(n)
        )
        city_constraints = sum(
            Constraint((sum(x[i, t] for t in range(n)) - 1) ** 2, label=f"c_{i}")
            for i in range(n)
        )

        A_penalty = float(np.max(self.distance_matrix) * n)
        H_qubo = cost + A_penalty * (time_constraints + city_constraints)

        model = H_qubo.compile()

        A_penalty = float(np.max(self.distance_matrix) * n)
        raw_qubo, classical_offset = model.to_qubo(feed_dict={"A": A_penalty})

        index_map = {f"x[{i}][{t}]": i * n + t for i in range(n) for t in range(n)}

        qubo_dict = {}
        for (u, v), coeff in raw_qubo.items():
            mapped_u = index_map[u]
            mapped_v = index_map[v]
            key = tuple(sorted((mapped_u, mapped_v)))
            qubo_dict[key] = qubo_dict.get(key, 0.0) + coeff

        ising_offset, h, J = qubo_to_ising(qubo_dict)

        self._energy_offset = classical_offset + ising_offset

        return ising_to_pauli_strings(h, J, num_q)

    #####################################################################################
    # Classical cost and decode

    def cost(self, tour: list) -> float:
        """
        Computes the total tour cost (sum of edge weights).

        Args:
            tour: list of city indices (0-indexed permutation).

        Returns:
            Total tour distance. Returns large penalty for invalid tours
            (None or repeated cities).
        """
        if tour is None:
            return self._penalty()
        if len(set(tour)) < self.n_cities:
            return self._penalty()
        total = 0
        for i in range(self.n_cities):
            total += self.distance_matrix[tour[i]][tour[(i + 1) % self.n_cities]]
        return total

    def costs(self, bitstrings: list[str]) -> np.ndarray:
        """
        cost(decode(b)) for every bitstring, as one numpy operation per tour
        position. Same values as cost(): the edges are added in the same
        order (0 -> 1, 1 -> 2, ..., last -> 0), so the floating-point sums
        are identical. Falls back to cost() when a tour is invalid.

        Args:
            bitstrings: measured bitstrings.

        Returns:
            Array of costs, in the order of `bitstrings`.
        """
        tours = [self.decode(b) for b in bitstrings]
        n = self.n_cities
        if not tours:
            return np.zeros(0)
        if any(t is None or len(t) != n for t in tours):
            return np.array([self.cost(t) for t in tours])
        return self._tour_costs(np.asarray(tours, dtype=np.intp), tours)

    def _tour_costs(self, arr: np.ndarray, tours=None) -> np.ndarray:
        """
        Costs of the (B, n) tours `arr` (cost() row by row if any is
        invalid). With numba (`fast` extra): one compiled pass per tour
        (kernels/tour_costs.py), the same floats as the numpy path below.
        """
        n = self.n_cities
        d = np.asarray(self.distance_matrix)
        if _numba.AVAILABLE and d.dtype == np.float64 and n > 0 and arr.shape[1:] == (n,):
            total = np.empty(len(arr))
            valid = _tour_costs_kernel(arr.astype(np.int64, copy=False), np.ascontiguousarray(d), total)
        else:
            valid = (np.sort(arr, axis=1) == np.arange(n)).all()
            if valid:
                total = np.zeros(len(arr), dtype=np.result_type(d.dtype, np.float64))
                for i in range(n):
                    total += d[arr[:, i], arr[:, (i + 1) % n]]
        if not valid:
            return np.array([self.cost(t) for t in (arr.tolist() if tours is None else tours)])
        return total

    #: Permutation applied to every decoded tour by costs_from_bits
    #: (tour[tour_map]); set by Iterative alongside its patched decode, so
    #: both decode the same way. None: no permutation.
    tour_map: np.ndarray | None = None

    def costs_from_bits(self, bits: np.ndarray) -> np.ndarray:
        """
        costs() of bitstrings given as a (B, >= num_decision_qubits) uint8 bit array:
        the same values, decoded in one vectorized call when the encoding
        has decode_batch (else row by row through costs()). Overrides
        FVQEMixin.costs_from_bits, through which FVQE costs the outcomes
        of runner.execute_compiled (Counts.bits).

        Args:
            bits: bits[b, j] = character j of bitstring b.

        Returns:
            Array of B costs.
        """
        # Rows may hold a clbit per qubit: only the first num_decision_qubits
        # are measured (all but the circuit-decoded encodings' work qubits).
        bits = np.ascontiguousarray(np.asarray(bits)[:, : self.num_decision_qubits], dtype=np.uint8)
        if len(bits) == 0:
            return np.zeros(0)
        # decode() replaced on this instance (e.g. by Iterative) without a
        # tour_map describing it: only the row-by-row path knows it.
        patched = "decode" in self.__dict__ and self.tour_map is None
        tours = None if patched else self.encoding.decode_batch(bits, self.n_cities)
        if tours is None:
            chars = np.ascontiguousarray(bits + ord("0"))
            strings = [b.decode("ascii") for b in chars.view(f"S{bits.shape[1]}").ravel()]
            return self.costs(strings)
        arr = np.asarray(tours, dtype=np.intp)
        if self.tour_map is not None:
            arr = arr[:, self.tour_map]
        return self._tour_costs(arr)

    def decode(self, bitstring: str) -> list | None:
        """
        Decodes a bitstring to a tour using the current encoding.

        Args:
            bitstring: binary measurement string.

        Returns:
            Tour as list of city indices, or None if invalid.
        """
        return self.encoding.decode(bitstring, self.n_cities)

    def is_feasible(self, bitstring: str, threshold: float | None = None) -> bool:
        """
        Checks whether a bitstring encodes a valid solution of the problem below threshold.
        """
        route = self.decode(bitstring)

        if route is None:
            return False

        if len(route) != self.n_cities or len(set(route)) != self.n_cities:
            return False

        if threshold is not None:
            cost = 0.0

            for i in range(self.n_cities):
                city_a = route[i]
                city_b = route[(i + 1) % self.n_cities]

                cost += self.distance_matrix[city_a][city_b]

                if cost >= threshold:
                    return False

        return True

    def _penalty(self) -> float:
        """Large penalty cost for invalid tours."""
        return (self.n_cities + 1) * np.max(self.distance_matrix)

    def tour_gap(self, tour: list, optimal_cost: float) -> float:
        """
        Computes the optimality gap in percent.

        Args:
            tour:         decoded tour.
            optimal_cost: exact optimal tour cost.

        Returns:
            Gap = (cost / optimal_cost - 1) * 100
        """
        return (self.cost(tour) / optimal_cost - 1) * 100

    # Exact solver

    def solve_exactly(self) -> dict:
        """
        Solves TSP exactly using dynamic programming (Held-Karp).
        Needs python-tsp (`tsp` extra). Exponential: fine up to ~15 cities.

        Returns:
            Dict with keys:
                'tour':      optimal tour (list of city indices).
                'cost':      optimal tour cost.
                'solve_time': wall time in seconds.

        Raises:
            MissingDependencyError: if python-tsp is not installed.
        """
        solve_tsp_dynamic_programming = require(
            "python_tsp.exact", "tsp", feature="TSPProblem.solve_exactly"
        ).solve_tsp_dynamic_programming
        import time

        print("\n[Exact solution — dynamic programming]")

        start = time.time()
        tour, cost = solve_tsp_dynamic_programming(self.distance_matrix)
        elapsed = time.time() - start

        print(f"Optimal tour : {list(tour)}")
        print(f"Optimal cost : {round(float(cost), 2)}  ({elapsed:.3f}s)")

        return {
            "solution": list(tour),
            "tour": list(tour),
            "cost": float(cost),
            "solve_time": elapsed,
            "is_optimal": True,
        }

    def get_ilp_model(self):
        """
        Builds and returns the ILP model for the TSP problem
        using the Miller-Tucker-Zemlin (MTZ) formulation.
        """
        pyo = require("pyomo.environ", "ilp", feature="TSPProblem.get_ilp_model")

        n = len(self.distance_matrix)
        nodes = list(range(n))

        model = pyo.ConcreteModel("TSP_Model")

        model.x = pyo.Var(nodes, nodes, domain=pyo.Binary)
        model.u = pyo.Var(nodes, domain=pyo.Integers, bounds=(1, n - 1))

        model.objective = pyo.Objective(
            expr=sum(
                self.distance_matrix[i][j] * model.x[i, j]
                for i in nodes
                for j in nodes
                if i != j
            ),
            sense=pyo.minimize,
        )

        model.constraints = pyo.ConstraintList()

        for i in nodes:
            model.constraints.add(model.x[i, i] == 0)
            model.constraints.add(sum(model.x[i, j] for j in nodes if i != j) == 1)
            model.constraints.add(sum(model.x[j, i] for j in nodes if i != j) == 1)

        for i in range(1, n):
            for j in range(1, n):
                if i != j:
                    model.constraints.add(
                        model.u[i] - model.u[j] + n * model.x[i, j] <= n - 1
                    )

        return model

    def solve_ilp(self, **kwargs) -> dict:
        """
        Solves the ILP and remaps the generic output to exactly match
        the format of solve_exactly() for seamless downstream use.
        """
        raw_result = super().solve_ilp(**kwargs)

        return {
            "solution": raw_result["decoded"],
            "tour": raw_result["decoded"],
            "cost": raw_result.get("objective", raw_result.get("cost", 0)),
            "solve_time": raw_result.get("time", raw_result.get("solve_time", 0.0)),
            "is_optimal": raw_result["is_opt"],
        }

    def decode_ilp_solution(self, variables: dict) -> list:
        """
        Converts PuLP binary variables back into a sequenced tour list.
        Expects variables named 'x_i_j'.
        """
        n = self.n_cities
        edges = []

        for i in range(n):
            for j in range(n):
                if i != j:
                    var_name = f"x_{i}_{j}"
                    if variables.get(var_name, 0.0) > 0.5:
                        edges.append((i, j))

        if not edges:
            return []

        tour = [0]
        current_node = 0
        for _ in range(n - 1):
            next_node = next(v for u, v in edges if u == current_node)
            tour.append(next_node)
            current_node = next_node

        return tour

    def format_solution(self, decoded: list) -> str:
        """
        Returns a human-readable string for the tour.
        """
        if not decoded:
            return "No valid tour found."

        return " -> ".join(str(city) for city in decoded)

    # Instance generation and loading

    @classmethod
    def load(
        cls,
        size: int | None = None,
        seed: int = 0,
        file: str | None = None,
        encoding: TSPEncoding | str | None = None,
        opt_file: str | None = None,
        decoding: str | None = None,
    ) -> "TSPProblem":
        """
        One instance: random (`size` cities, `seed`) or read from `file`.

        The single entry point used by experiment builders, solvers and
        notebooks, so the same (size, seed) is the same instance everywhere.

        Args:
            size:     number of cities of a random instance.
            seed:     seed of the random instance.
            file:     TSPLIB (.tsp) or JSON instance file, instead of size.
            encoding: TSPEncoding, encoding name (e.g. "miller", see
                      TSPEncoding.available()), or None for one-hot.
            opt_file: TSPLIB tour file (.opt.tour) with the known optimal
                      tour of `file`; stored as `known_optimum` (nothing is
                      computed).
            decoding: decoding mode of an encoding given by name
                      ("classical" or "quantum", see TSPEncoding.decodings).

        Raises:
            ValueError: if not exactly one of size / file is given, if
                        opt_file is given without file, or the encoding name
                        is unknown.
        """
        if (size is None) == (file is None):
            raise ValueError("Give exactly one of size (random instance) or file.")
        if opt_file and not file:
            raise ValueError("opt_file needs file (the instance it is the optimum of).")
        loaded = cls.from_file(file, opt_file=opt_file) if file else None
        n_cities = loaded.n_cities if loaded else size
        if isinstance(encoding, str):
            from . import encodings  # noqa: F401  (registers every encoding)

            encoding = TSPEncoding.from_name(encoding, n_cities, decoding)
        elif decoding not in (None, getattr(encoding, "decoding", "classical")):
            raise ValueError("decoding is set by from_name: give the encoding by name.")
        if loaded:
            return loaded.with_encoding(encoding)
        return cls.generate_instance(n_cities=size, seed=seed, encoding=encoding)

    def with_encoding(self, encoding: TSPEncoding | None) -> "TSPProblem":
        """
        The same instance with another encoding (None: one-hot): same
        distances and instance_id, and the same known optimum and
        coordinates if any.
        """
        instance = type(self)(
            distance_matrix=self.distance_matrix,
            encoding=encoding,
            instance_id=self.instance_id,
        )
        instance.known_optimum = self.known_optimum
        if hasattr(self, "_coords"):
            instance._coords = self._coords
        return instance

    @classmethod
    def generate_instance(
        cls,
        n_cities: int,
        min_coord: float = 0,
        max_coord: float = 1,
        seed: int | None = None,
        encoding: TSPEncoding = None,
    ) -> "TSPProblem":
        """
        Generates a random Euclidean TSP instance.

        Args:
            n_cities:  number of cities.
            min_coord: minimum coordinate value.
            max_coord: maximum coordinate value.
            seed:      random seed for reproducibility.
            encoding:  TSPEncoding to use.

        Returns:
            TSPProblem with randomly placed cities.

        Raises:
            ValueError: if n_cities < 3.
        """
        if n_cities < 3:
            raise ValueError(f"TSP requires at least 3 cities, got {n_cities}.")

        rng = np.random.default_rng(seed)
        coords = rng.uniform(min_coord, max_coord, size=(n_cities, 2))

        distance = np.zeros((n_cities, n_cities), dtype=float)
        for i in range(n_cities):
            for j in range(i + 1, n_cities):
                d = np.sqrt(
                    (coords[i][0] - coords[j][0]) ** 2
                    + (coords[i][1] - coords[j][1]) ** 2
                )
                distance[i][j] = d
                distance[j][i] = d

        instance = cls(
            distance_matrix=distance,
            encoding=encoding,
            name=f"TSP-{n_cities}",
            instance_id=f"random_n{n_cities}_seed{seed}",
        )
        instance._coords = coords  # store for visualisation
        cached = random_optimum(instance.instance_id) if seed is not None else None
        if cached is not None:
            tour = cached["tour"]
            cost = float(instance.cost(tour))
            if abs(cost - cached["cost"]) > 1e-9 * max(1.0, abs(cost)):
                warnings.warn(
                    f"{instance.instance_id}: the cached optimal tour costs {cost} on "
                    f"this instance, {cached['cost']} in the cache; cache entry ignored."
                )
            else:
                instance.known_optimum = {
                    "solution": tour,
                    "tour": tour,
                    "cost": cost,
                    "source": f"random_optima cache ({cached['source']})",
                }
        return instance

    @classmethod
    def create_tsplib_file(self, filename, data):
        """Generate a TSPLIB files from coordinates"""
        with open(filename, "w") as f:
            f.write("NAME : Laposte_Pic_Network\n")
            f.write("TYPE : TSP\n")
            f.write(f"DIMENSION : {len(data)}\n")
            f.write("EDGE_WEIGHT_TYPE : EUC_2D\n")
            f.write("NODE_COORD_SECTION\n")
            f.writelines(
                f"{i} {lon:.5f} {lat:.5f}\n"
                for i, (_, _, _, lat, lon) in enumerate(data, 1)
            )
            f.write("EOF\n")

        print(f"TSPLIB file created : {filename}")

    @classmethod
    def from_file(
        cls,
        filepath: str,
        format: str | None = None,
        encoding: TSPEncoding = None,
        opt_file: str | None = None,
    ) -> "TSPProblem":
        """
        Loads a TSP instance from file.

        Supported formats:
            'tsplib' — TSPLIB95 format (.tsp / .atsp files)
            'json'   — simple JSON with distance_matrix key
            None     — inferred from extension (.tsp → tsplib, .json → json)

        Args:
            filepath: path to the instance file.
            format:   format hint.
            encoding: TSPEncoding to use.
            opt_file: TSPLIB tour file with the known optimal tour (TSPLIB
                      instances only), stored as `known_optimum`.

        Returns:
            TSPProblem loaded from file.

        Raises:
            ImportError: if tsplib95 not installed for TSPLIB format.
            ValueError:  if format is unsupported.
        """
        import os

        ext = os.path.splitext(filepath)[1].lower()
        format = format or {".json": "json"}.get(ext, "tsplib")

        if opt_file and format != "tsplib":
            raise ValueError("opt_file is only supported with TSPLIB instances.")
        if format == "tsplib":
            instance = cls._from_tsplib(filepath, encoding, opt_file)
        elif format == "json":
            instance = cls._from_json(filepath, encoding)
        else:
            raise ValueError(
                f"Unsupported format: '{format}'. Choose 'tsplib' or 'json'."
            )

        return instance

    @classmethod
    def _from_tsplib(cls, filepath, encoding, opt_file=None):
        tsplib95 = require("tsplib95", "tsp", feature="Loading TSPLIB files")
        problem = tsplib95.load(filepath)
        # Node ids depend on the file: coordinate-based instances are 1-based,
        # but explicit matrices without a coordinate section default to 0-based.
        nodes = list(problem.get_nodes())
        index = {node: i for i, node in enumerate(nodes)}
        n = len(nodes)
        # Every ordered pair: asymmetric (ATSP) instances have d(i,j) != d(j,i).
        distance = np.zeros((n, n), dtype=float)
        for i in range(n):
            for j in range(n):
                if i != j:
                    distance[i][j] = problem.get_weight(nodes[i], nodes[j])
        name = problem.name or os.path.basename(filepath)
        # instance_id: the file name without extension (headers' NAME is not
        # consistent, e.g. "ulysses16.tsp" vs "burma14").
        instance = cls(
            distance_matrix=distance,
            encoding=encoding,
            name=name,
            instance_id=os.path.splitext(os.path.basename(filepath))[0],
        )

        # Coordinates for drawing (GEO: latitude, longitude -> plot (lon, lat)).
        coords = problem.node_coords or problem.display_data
        if coords and all(node in coords for node in nodes):
            points = [tuple(coords[node][:2]) for node in nodes]
            if problem.edge_weight_type == "GEO":
                points = [(lon, lat) for lat, lon in points]
            instance._coords = points

        if opt_file:
            tours = tsplib95.load(opt_file).tours
            if not tours:
                raise ValueError(f"{opt_file}: no TOUR_SECTION.")
            ids = list(tours[0])
            # TSPLIB tours number cities 1..n, but tsplib95 numbers the nodes
            # of explicit-matrix instances (no coordinates) 0..n-1.
            if nodes == list(range(n)) and sorted(ids) == list(range(1, n + 1)):
                ids = [node - 1 for node in ids]
            try:
                tour = [index[node] for node in ids]
            except KeyError as e:
                raise ValueError(f"{opt_file}: node {e} is not in {filepath}.") from None
            if sorted(tour) != list(range(n)):
                raise ValueError(f"{opt_file}: the tour does not visit the {n} cities once each.")
            instance.known_optimum = {
                "solution": tour,
                "tour": tour,
                "cost": float(instance.cost(tour)),
                "source": f"opt file {os.path.basename(opt_file)}",
            }

        # Published TSPLIB optimum: the known optimum when there is no tour
        # file, a cross-check of the distance conventions when there is one.
        published = tsplib_optimum(os.path.splitext(os.path.basename(filepath))[0])
        if published is not None:
            if instance.known_optimum is None:
                instance.known_optimum = {
                    "solution": None,
                    "tour": None,
                    "cost": float(published),
                    "source": "TSPLIB published optimum",
                }
            elif abs(instance.known_optimum["cost"] - published) > 0.5:
                warnings.warn(
                    f"{os.path.basename(filepath)}: the optimal tour costs "
                    f"{instance.known_optimum['cost']:g} here, TSPLIB publishes "
                    f"{published} (distance convention?)."
                )
        return instance

    @classmethod
    def _from_json(cls, filepath, encoding):
        import json

        with open(filepath) as f:
            data = json.load(f)
        distance = np.array(data["distance_matrix"])
        name = data.get("name", "TSP")
        return cls(
            distance_matrix=distance,
            encoding=encoding,
            name=name,
            instance_id=os.path.basename(name),
        )

    # Instance files (TSPLIB .tsp / .atsp, or JSON with a distance_matrix)
    INSTANCE_EXTENSIONS = (".tsp", ".atsp", ".json")

    @classmethod
    def instance_files(cls, source) -> list[str]:
        """
        Instance files designated by `source`, sorted and without duplicates.

        Args:
            source: a file, a folder (its .tsp/.atsp/.json files), a glob
                    pattern (e.g. "instances/gr*.tsp"), or a list of those.

        Raises:
            FileNotFoundError: if an entry matches no file.
        """
        import glob

        entries = source if isinstance(source, (list, tuple)) else [source]
        files = []
        for entry in entries:
            entry = os.path.expanduser(str(entry))
            if os.path.isdir(entry):
                found = [
                    os.path.join(entry, f)
                    for f in os.listdir(entry)
                    if f.lower().endswith(cls.INSTANCE_EXTENSIONS)
                ]
            elif glob.has_magic(entry):
                found = [f for f in glob.glob(entry) if os.path.isfile(f)]
            elif os.path.isfile(entry):
                found = [entry]
            else:
                found = []
            if not found:
                raise FileNotFoundError(f"No instance file matches {entry!r}.")
            files.extend(found)
        return sorted(dict.fromkeys(files))

    @staticmethod
    def file_size(filepath: str) -> int:
        """
        Number of cities of an instance file, read from its header (TSPLIB
        DIMENSION) without loading the whole instance.
        """
        if filepath.lower().endswith(".json"):
            import json

            with open(filepath) as f:
                return len(json.load(f)["distance_matrix"])
        with open(filepath) as f:
            for line in f:
                key, _, value = line.partition(":")
                if key.strip().upper() == "DIMENSION":
                    return int(value.strip())
                if key.strip().upper().endswith("_SECTION"):
                    break
        raise ValueError(f"{filepath}: no DIMENSION in the TSPLIB header.")

    @staticmethod
    def opt_file_for(filepath: str) -> str | None:
        """The TSPLIB optimal tour next to `filepath` (x.tsp -> x.opt.tour), if any."""
        candidate = os.path.splitext(filepath)[0] + ".opt.tour"
        return candidate if os.path.isfile(candidate) else None

    @classmethod
    def from_directory(
        cls,
        dirpath: str,
        format: str | None = None,
        encoding: TSPEncoding = None,
        opt_files: bool = True,
    ) -> list:
        """
        Loads all TSP instances (.tsp, .atsp, .json) of a directory.

        Args:
            dirpath:   path to directory (or anything instance_files accepts).
            format:    format hint applied to all files.
            encoding:  TSPEncoding to use for all instances.
            opt_files: read x.opt.tour next to each x.tsp as its known optimum.

        Returns:
            List of TSPProblem instances, sorted by file name.
        """
        return [
            cls.from_file(
                path,
                format=format,
                encoding=encoding,
                opt_file=cls.opt_file_for(path) if opt_files else None,
            )
            for path in cls.instance_files(dirpath)
        ]

    # Visualisation

    def draw_instance(self, filepath: str = "./img/tsp_instance.png"):
        """Draws the TSP graph."""
        plt = require("matplotlib.pyplot", "tsp", feature="TSP drawing")
        nx = require("networkx", "tsp", feature="TSP drawing")

        G = self._build_graph()
        pos = (
            {i: tuple(self._coords[i]) for i in range(self.n_cities)}
            if hasattr(self, "_coords")
            else nx.spring_layout(G, seed=42)
        )
        nx.draw(G, pos, with_labels=True, node_size=500, node_color="lightblue")
        edge_labels = nx.get_edge_attributes(G, "weight")
        nx.draw_networkx_edge_labels(G, pos, edge_labels)
        plt.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Instance saved to {filepath}")

    def draw_solution(
        self,
        tour: list,
        filepath: str = "./img/tsp_solution.png",
        optimal_solution: list | None = None,
    ):
        """
        Draws the TSP graph with the solution tour highlighted.

        Args:
            tour:             solved tour (list of city indices).
            filepath:         output image path (folders are created).
            optimal_solution: optimal tour; if given, drawn dashed in green.
        """
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        optimal_tour = optimal_solution
        plt = require("matplotlib.pyplot", "tsp", feature="TSP drawing")
        nx = require("networkx", "tsp", feature="TSP drawing")

        G = self._build_graph()
        pos = (
            {i: tuple(self._coords[i]) for i in range(self.n_cities)}
            if hasattr(self, "_coords")
            else nx.spring_layout(G, seed=42)
        )

        nx.draw_networkx_nodes(G, pos, node_size=500, node_color="lightblue")
        nx.draw_networkx_labels(G, pos)

        # Draw tour edges
        tour_edges = [
            (tour[i], tour[(i + 1) % self.n_cities]) for i in range(self.n_cities)
        ]
        nx.draw_networkx_edges(G, pos, edgelist=tour_edges, width=2, edge_color="red")

        if optimal_tour:
            opt_edges = [
                (optimal_tour[i], optimal_tour[(i + 1) % self.n_cities])
                for i in range(self.n_cities)
            ]
            nx.draw_networkx_edges(
                G, pos, edgelist=opt_edges, width=1, edge_color="green", style="dashed"
            )

        cost = self.cost(tour)
        plt.title(f"TSP Solution — Cost: {cost}")
        plt.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Solution saved to {filepath}")

    def _build_graph(self) -> nx.Graph:
        """Complete graph on the cities with distance weights (networkx)."""
        nx = require("networkx", "tsp", feature="TSP drawing")
        G = nx.complete_graph(self.n_cities)
        for i, j, d in G.edges(data=True):
            d["weight"] = self.distance_matrix[i][j]
        return G
