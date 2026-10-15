"""
tsp_problem/problem.py

Travelling Salesman Problem encoded for quantum solving with FVQE.

Supports multiple encodings (Lehmer, Gray-Trotter, Lorenzo) as injectable
strategies, and loading instances from random generation or TSPLIB files.

Exact solver uses python_tsp (dynamic programming) as ground truth.
"""

import os

import networkx as nx
import numpy as np
from quantum_or_lib.converters.ising import ising_to_pauli_strings, qubo_to_ising
from quantum_or_lib.core.mixins.fvqe import FVQEMixin
from quantum_or_lib.core.mixins.ilp import ILPMixin
from quantum_or_lib.core.mixins.qaoa import QAOAMixin
from quantum_or_lib.core.problem import QuantumOptimizationProblem

from .encodings._base import TSPEncoding
from .encodings.one_hot import OneHotEncoding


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
            encoding:        TSPEncoding instance. Defaults to LehmerEncoding.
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

        super().__init__(name=f"TSP-{encoding.name}", instance_id=instance_id)
        self.distance_matrix = distance_matrix
        self.n_cities = n
        self.encoding = encoding or OneHotEncoding()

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
        return self.num_qubits  # all qubits are decision qubits for FVQE

    def get_ancillas(self) -> list:
        return []

    #####################################################################################
    # FVQEMixin interface

    def get_hamiltonian(self) -> list:
        """
        TSP cost Hamiltonian as (coefficient, pauli_str) list.
        Not used directly by FVQE (cost computed classically from counts),
        but required by the mixin interface.

        Returns empty list — FVQE uses cost_fn instead.
        """
        return []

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
        TSP cost Hamiltonian for QAOA using one-hot encoding.

        Qubit ordering: x_{city, time} → qubit index = city * n + time
        Total qubits: n_cities²

        H = A * H_constraints + B * H_distances
        - H_constraints: penalises rows/cols != 1 (one city per time, one time per city)
        - H_distances: encodes edge costs between consecutive time steps

        Returns:
            List of (coefficient, pauli_string) tuples.
        """
        try:
            from pyqubo import Array, Constraint
        except:
            raise ImportError(
                "pyqubo is missing. Try installing it with pip install .[qubo]"
            )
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
        Requires python_tsp: pip install python_tsp

        Returns:
            Dict with keys:
                'tour':      optimal tour (list of city indices).
                'cost':      optimal tour cost.
                'solve_time': wall time in seconds.

        Raises:
            ImportError: if python_tsp is not installed.
        """
        try:
            from python_tsp.exact import solve_tsp_dynamic_programming
        except ImportError:
            raise ImportError(
                "python_tsp is required for exact TSP solving. "
                "Install with: pip install python_tsp"
            )
        import time

        print("\n[Exact solution — dynamic programming]")

        start = time.time()
        tour, cost = solve_tsp_dynamic_programming(self.distance_matrix)
        elapsed = time.time() - start

        print(f"Optimal tour : {list(tour)}")
        print(f"Optimal cost : {round(float(cost), 2)}  ({elapsed:.3f}s)")

        return {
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
        import pyomo.environ as pyo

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
    ) -> "TSPProblem":
        """
        Loads a TSP instance from file.

        Supported formats:
            'tsplib' — TSPLIB95 format (.tsp files)
            'json'   — simple JSON with distance_matrix key
            None     — inferred from extension (.tsp → tsplib, .json → json)

        Args:
            filepath: path to the instance file.
            format:   format hint.
            encoding: TSPEncoding to use.

        Returns:
            TSPProblem loaded from file.

        Raises:
            ImportError: if tsplib95 not installed for TSPLIB format.
            ValueError:  if format is unsupported.
        """
        import os

        ext = os.path.splitext(filepath)[1].lower()
        format = format or {".tsp": "tsplib", ".json": "json"}.get(ext, "tsplib")

        if format == "tsplib":
            instance = cls._from_tsplib(filepath, encoding)
        elif format == "json":
            instance = cls._from_json(filepath, encoding)
        else:
            raise ValueError(
                f"Unsupported format: '{format}'. Choose 'tsplib' or 'json'."
            )

        return instance

    @classmethod
    def _from_tsplib(cls, filepath, encoding):
        try:
            import tsplib95
        except ImportError:
            raise ImportError(
                "tsplib95 is required to load TSPLIB files. "
                "Install with: pip install tsplib95"
            )
        problem = tsplib95.load(filepath)
        n = problem.dimension
        distance = np.zeros((n, n), dtype=float)
        for i in range(n):
            for j in range(i, n):
                edge = i + 1, j + 1
                distance[i][j] = problem.get_weight(*edge)
                distance[j][i] = problem.get_weight(*edge)
        name = problem.name or os.path.basename(filepath)
        return cls(
            distance_matrix=distance,
            encoding=encoding,
            name=name,
            instance_id=os.path.basename(name),
        )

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

    @classmethod
    def from_directory(
        cls,
        dirpath: str,
        format: str | None = None,
        encoding: TSPEncoding = None,
    ) -> list:
        """
        Loads all TSP instances from a directory.

        Args:
            dirpath:  path to directory.
            format:   format hint applied to all files.
            encoding: TSPEncoding to use for all instances.

        Returns:
            List of TSPProblem instances.
        """
        import os

        instances = []
        for filename in sorted(os.listdir(dirpath)):
            filepath = os.path.join(dirpath, filename)
            if os.path.isfile(filepath):
                try:
                    instances.append(
                        cls.from_file(
                            filepath,
                            format=format,
                            encoding=encoding,
                            instance_id=os.path.basename(filename),
                        )
                    )
                except Exception:
                    pass
        return instances

    # Visualisation

    def draw_instance(self, filepath: str = "./img/tsp_instance.png"):
        """Draws the TSP graph."""
        import matplotlib.pyplot as plt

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
        optimal_tour: list | None = None,
    ):
        """
        Draws the TSP graph with the solution tour highlighted.

        Args:
            tour:          solved tour (list of city indices).
            filepath:      output image path.
            optimal_tour:  if provided, also draws optimal in dashed green.
        """
        import matplotlib.pyplot as plt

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
        G = nx.complete_graph(self.n_cities)
        for i, j, d in G.edges(data=True):
            d["weight"] = self.distance_matrix[i][j]
        return G
