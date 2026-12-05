r"""
cheeger_problem/cheeger.py

Cheeger Cut Problem encoded for quantum solving with FVQE.

Uses binary encoding with n-1 qubits (vertex 1 fixed to break symmetry).
Normalized Cheeger cut = |∂S| / min(|S|, |V\S|)
"""

import os
from typing import Optional, List, Tuple

import numpy as np

from quantum_or_lib.core.mixins.fvqe import FVQEMixin
from quantum_or_lib.core.problem import QuantumOptimizationProblem

from quantum_or_problems.ansatz.ansatz_test import one_layer_brickwork_ansatz

class CheegerProblem(QuantumOptimizationProblem, FVQEMixin):
    """
    Cheeger Cut Problem.

    Binary encoding with n-1 qubits: vertex 1 is fixed to break symmetry.
    Bits correspond to vertices 2..n (bit i = vertex i+1).

    Symmetry handling:
    - If majority of bits are 1, flip interpretation and include vertex 1
    - If all bits are 0, S = {1} (single vertex partition)

    Optimized for sparse graphs using adjacency list representation.
    """

    def __init__(
        self,
        adjacency_list: List[List[int]],
        name: str = "CheegerCut",
        instance_id: Optional[str] = None,
    ):
        """
        Args:
            adjacency_list: Adjacency list where adjacency_list[v] contains
                           neighbors of vertex v+1 (0-indexed internally).
            name:           Display name for this instance.
            instance_id:    Unique identifier for the instance.

        Raises:
            ValueError: if adjacency_list is empty or invalid.
        """
        n_vertices = len(adjacency_list)

        if n_vertices < 2:
            raise ValueError(f"Cheeger problem requires at least 2 vertices, got {n_vertices}.")

        # Validate adjacency list (1-indexed vertices in file format)
        for v, neighbors in enumerate(adjacency_list):
            for u in neighbors:
                if u < 1 or u > n_vertices:
                    raise ValueError(f"Vertex {u} out of bounds for {n_vertices}-vertex graph.")

        super().__init__(name=name, instance_id=instance_id)
        self.adjacency_list = adjacency_list
        self.n_vertices = n_vertices

        # Cache for computed costs to avoid redundant calculations
        # (keyed by the frozen partition S).
        self._cost_cache = {}

    #####################################################################################
    # QuantumOptimizationProblem interface

    @property
    def num_decision_variables(self) -> int:
        """Number of vertices minus 1 (vertex 1 fixed)."""
        return self.n_vertices - 1

    @property
    def num_qubits(self) -> int:
        """n-1 qubits for binary encoding (vertex 1 fixed for symmetry breaking)."""
        return self.n_vertices - 1

    @property
    def num_decision_qubits(self) -> int:
        """All qubits are decision qubits for FVQE."""
        return self.num_qubits

    def get_ancillas(self) -> List:
        """No ancilla qubits needed for Cheeger cut."""
        return []

    #####################################################################################
    # FVQEMixin interface

    def get_hamiltonian(self) -> List[Tuple[float, str]]:
        """
        Cheeger cost Hamiltonian as (coefficient, pauli_string) list.

        Not used directly by FVQE (cost computed classically from counts),
        but required by the mixin interface.

        Returns empty list — FVQE uses cost_fn instead.
        """
        return []

    def get_filter_order(self) -> int:
        """Filter order for spectral filtering."""
        return 1

    def get_ansatz(self):
        """Ansatz callable(qc, theta, num_qubits, p): one-layer brickwork."""
        return one_layer_brickwork_ansatz

    def get_ansatz_parameters(self) -> dict:
        """Initial parameters for the ansatz."""
        return {"initial_params": self.get_initial_params(p=1)}

    def get_initial_params(self, p: int) -> np.ndarray:
        """
        Initial parameters for p layers.

        Args:
            p: Number of layers.

        Returns:
            Array of initial parameters.
        """
        n_params = p * self.num_qubits
        return np.full(n_params, np.pi / 4)

    def initial_params(self, n_qubits: int, p: int) -> np.ndarray:
        """Static method for parameter initialization."""
        return np.full(p * n_qubits, np.pi / 4)

    #####################################################################################
    # Abstract method implementations (required by QuantumOptimizationProblem)

    def is_feasible(self, bitstring: str, threshold: Optional[float] = None) -> bool:
        """
        Checks whether a bitstring encodes a valid solution.

        For Cheeger cut, any non-trivial partition is feasible.

        Args:
            bitstring: Binary measurement string (length = n-1).
            threshold: If provided, also checks if cost < threshold.

        Returns:
            True if bitstring decodes to valid partition.
        """
        # Check bitstring length
        if len(bitstring) != self.num_qubits:
            return False

        # Decode and validate partition
        S = self.decode(bitstring)

        if not self.validate_partition(S):
            return False

        # If threshold provided, check cost
        if threshold is not None:
            cost = self.cost(S)
            if cost >= threshold:
                return False

        return True

    def draw_solution(
        self,
        S: set,
        filepath: str = "./img/cheeger_solution.png",
        optimal_solution: set | None = None,
    ):
        """
        Draws the graph with the partition solution highlighted.

        Args:
            S: Partition set (1-indexed vertices).
            filepath: Output image path.
            optimal_solution: optimal partition to show alongside.
        """
        raise NotImplementedError(
            "Visualization requires matplotlib + networkx. "
            "Import required packages and implement graph drawing."
        )

    #####################################################################################
    # Cost computation - matching prototype exactly

    def decode(self, bitstring: str) -> set:
        """
        Decodes a bitstring to partition set S (matching prototype logic).

        Bitstring format: n-1 bits corresponding to vertices 2..n
        - bit at position i corresponds to vertex i+2
        - Special symmetry handling: if > n/2 ones, flip interpretation

        Args:
            bitstring: Binary measurement string (length = n-1).

        Returns:
            Set of vertex indices (1-indexed) in partition S.
        """
        n = self.n_vertices
        S = set()

        # Count ones in the bitstring
        ones_count = sum(1 for b in bitstring if b == '1')

        # Symmetry breaking: flip if majority are 1s
        if ones_count > n / 2:
            S.add(1)  # Keep vertex 1 in S
            # Flip all bits
            bitstring = ''.join('0' if b == '1' else '1' for b in bitstring)

        # Handle special case: all zeros means S = {1}
        if bitstring == '0' * (n - 1):
            S = {1}
        else:
            # Add vertices where bit is 1 (bit i → vertex i+2)
            for i, bit in enumerate(bitstring):
                if bit == '1':
                    S.add(i + 2)

        return S

    def compute_cost(self, S: set) -> Tuple[float, set]:
        r"""
        Computes Cheeger cut cost for partition S.

        Cheeger ratio: |∂S| / min(|S|, |V\S|)
        where ∂S = edges crossing the cut (one endpoint in S, one outside)

        Args:
            S: Partition set of vertices (1-indexed).

        Returns:
            Tuple of (cost, S).
        """
        n = self.n_vertices

        # Handle empty or trivial partitions
        if len(S) == 0:
            return (float('inf'), S)
        if len(S) == n:
            return (float('inf'), S)

        # Count cut edges using adjacency list (O(m) where m = edges)
        cut_size = 0
        for v in S:
            # Convert 1-indexed to 0-indexed for list access
            neighbors = self.adjacency_list[v - 1]
            for u in neighbors:
                if u not in S:
                    cut_size += 1

        # Normalization factor
        partition_sizes = (len(S), n - len(S))
        normalization = min(partition_sizes)

        # Compute Cheeger ratio
        cost = cut_size / normalization if normalization > 0 else float('inf')

        return (cost, S)

    def cost(self, S: set) -> float:
        """
        Computes Cheeger cut cost of a decoded solution (a partition, as
        returned by decode()): algorithms call cost(decode(bitstring)).

        Cached for efficiency when evaluating multiple measurements.

        Args:
            S: Partition set of vertices (1-indexed).

        Returns:
            Cheeger cut ratio.
        """
        key = frozenset(S)
        if key not in self._cost_cache:
            self._cost_cache[key] = self.compute_cost(S)[0]
        return self._cost_cache[key]

    def clear_cache(self):
        """Clear the cost cache."""
        self._cost_cache.clear()

    #####################################################################################
    # Instance loading

    @classmethod
    def from_file(cls, filepath: str, name: Optional[str] = None) -> "CheegerProblem":
        """
        Loads a graph from file (matching prototype import_graph_data).

        Args:
            filepath: Path to file with space-separated neighbor lists.
                      Each line represents neighbors of vertex v+1.
            name:     Display name (defaults to filename).

        Returns:
            CheegerProblem instance.

        Raises:
            FileNotFoundError: if file doesn't exist.
            ValueError: if file contains invalid data.
        """
        instance_id = os.path.basename(filepath)
        display_name = name or os.path.splitext(os.path.basename(filepath))[0]

        with open(filepath, 'r') as f:
            graph_data = [
                list(map(int, line.strip().split()))
                for line in f if line.strip()
            ]

        if not graph_data:
            raise ValueError(f"Empty graph data in {filepath}")

        return cls(
            adjacency_list=graph_data,
            name=display_name,
            instance_id=instance_id,
        )

    @classmethod
    def from_directory(cls, dirpath: str) -> List["CheegerProblem"]:
        """
        Loads all graph files from a directory.

        Args:
            dirpath: Path to directory containing graph files.

        Returns:
            List of CheegerProblem instances.
        """
        instances = []
        for filename in sorted(os.listdir(dirpath)):
            filepath = os.path.join(dirpath, filename)
            if os.path.isfile(filepath):
                try:
                    instances.append(
                        cls.from_file(filepath, name=os.path.splitext(filename)[0])
                    )
                except Exception as e:
                    print(f"Warning: Failed to load {filename}: {e}")
        return instances

    #####################################################################################
    # Placeholder for classical solver

    def solve_classically_approximate(self, **kwargs) -> dict:
        """Placeholder for classical approximation algorithm."""
        raise NotImplementedError(
            "Classical approximate solver not yet implemented. "
            "Available approximations: spectral clustering, flow-based, greedy."
        )

    def solve_exactly(self) -> dict:
        """Placeholder for exact solver (NP-hard problem)."""
        raise NotImplementedError(
            "Exact solver not feasible for NP-hard Cheeger cut. "
            "Use solve_classically_approximate() for heuristic solutions."
        )

    #####################################################################################
    # Solution analysis

    def validate_partition(self, S: set) -> bool:
        """
        Validates that S is a valid partition.

        Args:
            S: Partition set.

        Returns:
            True if valid (non-empty, proper subset of V).
        """
        return (
            len(S) > 0 and
            len(S) < self.n_vertices and
            all(1 <= v <= self.n_vertices for v in S)
        )

    def format_solution(self, S: set) -> str:
        """
        Returns a human-readable string for the partition.

        Args:
            S: Partition set (1-indexed).

        Returns:
            Formatted string describing partition.
        """
        S_sorted = sorted(S)
        V_minus_S = [v for v in range(1, self.n_vertices + 1) if v not in S]

        return (
            f"S = {S_sorted} (size={len(S)})\n"
            f"V\\S = {V_minus_S} (size={len(V_minus_S)})\n"
            f"|∂S| = {self.count_cut_edges(S)} edges\n"
            f"Cheeger ratio = {self.compute_cost(S)[0]:.4f}"
        )

    def count_cut_edges(self, S: set) -> int:
        """
        Counts edges crossing the cut.

        Args:
            S: Partition set.

        Returns:
            Number of cut edges.
        """
        cut_size = 0
        for v in S:
            neighbors = self.adjacency_list[v - 1]
            for u in neighbors:
                if u not in S:
                    cut_size += 1
        return cut_size

    #####################################################################################
    # Utility

    def graph_statistics(self) -> dict:
        """
        Returns basic graph statistics.

        Returns:
            Dictionary with vertex count, edge count, density, degree stats.
        """
        # Count edges (each counted twice in adj list)
        edge_count = sum(len(neighbors) for neighbors in self.adjacency_list) // 2
        max_edges = self.n_vertices * (self.n_vertices - 1) // 2
        density = edge_count / max_edges if max_edges > 0 else 0

        degrees = [len(neighbors) for neighbors in self.adjacency_list]

        return {
            "vertices": self.n_vertices,
            "qubits": self.num_qubits,  # n-1
            "edges": edge_count,
            "density": density,
            "avg_degree": float(np.mean(degrees)),
            "max_degree": max(degrees),
            "min_degree": min(degrees),
        }
