"""
vertex_cover_problem/problem.py

Minimum Vertex Cover problem encoded as a quantum oracle for Grover search.

A vertex cover is a subset S of nodes such that every edge has at least
one endpoint in S. The minimum vertex cover minimises |S|.

Oracle structure:
    Phase 1 — edge coverage check:
        For each edge (u, v): check (node_u OR node_v) via X·mcx·X pattern.
        Result stored in one clause qubit per edge.

    Phase 2 — cardinality constraint:
        Count selected nodes via popcount → compare with threshold via leq.
        Result stored in inf qubit.

    Phase 3 — AND all results:
        mcx over all clause qubits + inf qubit → output qubit q.

    Phase 4 — uncompute phases 2 and 1 in reverse order.
"""

import itertools
import math
import os

from quantum_or_lib.arithmetic.comparators import apply_leq
from quantum_or_lib.arithmetic.counting import apply_popcount, apply_un_popcount
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.mixins.ilp import ILPMixin
from quantum_or_lib.core.mixins.qmf import QMFMixin
from quantum_or_lib.core.problem import QuantumOptimizationProblem
from quantum_or_lib.primitives.encodings import encode

from quantum_or_problems._optional import require


class VertexCoverProblem(QuantumOptimizationProblem, QMFMixin, ILPMixin):
    """
    Minimum Vertex Cover problem.

    Encodes a graph as an oracle that marks states representing
    valid vertex covers of cardinality strictly below the given threshold.
    """

    def __init__(self, n_nodes: int, edges: list, instance_id: str | None = None):
        """
        Args:
            n_nodes: number of nodes in the graph (nodes indexed 1..n).
            edges:   list of (u, v) tuples representing undirected edges.
                     Nodes are 1-indexed.
            instance_id: identifier of the instance (default: random).

        Raises:
            ValueError: if n_nodes < 2.
            ValueError: if any edge references a node outside [1, n_nodes].
        """
        if n_nodes < 2:
            raise ValueError(f"n_nodes must be at least 2, got {n_nodes}.")
        for u, v in edges:
            if not (1 <= u <= n_nodes and 1 <= v <= n_nodes):
                raise ValueError(
                    f"Edge ({u}, {v}) references node outside [1, {n_nodes}]."
                )

        super().__init__(name="VertexCover", instance_id=instance_id)
        self.n_nodes = n_nodes
        self.edges = edges
        self.n_edges = len(edges)

        # Derived register sizes
        self._n_card_bits = math.ceil(math.log2(n_nodes)) + 1  # holds values 0..n
        self._n_buffer_bits = self._n_card_bits  # same size for buffer

    @classmethod
    def path_graph(cls, n_nodes: int) -> "VertexCoverProblem":
        """Path 1-2-...-n: the smallest test instances (n=4: 20 qubits)."""
        return cls(
            n_nodes=n_nodes,
            edges=[(i, i + 1) for i in range(1, n_nodes)],
            instance_id=f"path{n_nodes}",
        )

    # ------------------------------------------------------------------
    # Qubit layout
    # ------------------------------------------------------------------
    #
    #   nodes     : n_nodes qubits         — solution variables (1 qubit = 1 node)
    #   clauses   : n_edges qubits         — one per edge coverage check
    #   card      : n_card_bits+1 qubits   — popcount accumulator
    #   buffer    : n_card_bits qubits     — single-bit value input for popcount
    #   carry     : 1 qubit                — carry for adder
    #   inf       : 1 qubit                — result of leq (card <= threshold)
    #   anc       : n_edges qubits         — ancillas for n_cnot
    #   q         : 1 qubit                — final output (Grover target)
    #
    # Total: n + m + (k+1) + k + 1 + 1 + m + 1
    #      = 2n + 2m + 2k + 4   where k = ceil(log2(n))+1
    @property
    def num_decision_qubits(self) -> int:
        return self.n_nodes  # just the node register

    @property
    def num_qubits(self) -> int:
        """
        Total number of qubits required for the oracle.

        Returns:
            Total qubit count as a positive integer.
        """
        n = self.n_nodes
        m = self.n_edges
        k = self._n_card_bits
        return n + m + (k + 1) + k + 1 + 1 + m + 1

    def get_ancillas(self) -> list:
        reg = self._register_layout()
        needed = max(0, self.n_nodes - 2)
        return reg["anc"][:needed]

    def _register_layout(self):
        """
        Returns qubit index slices for each register.

        Returns:
            Dict mapping register name to list of qubit indices.
        """
        n = self.n_nodes
        m = self.n_edges
        k = self._n_card_bits

        offset = 0
        nodes = list(range(offset, offset + n))
        offset += n
        clauses = list(range(offset, offset + m))
        offset += m
        card = list(range(offset, offset + k + 1))
        offset += k + 1
        buffer = list(range(offset, offset + k))
        offset += k
        carry = list(range(offset, offset + 1))
        offset += 1
        inf = list(range(offset, offset + 1))
        offset += 1
        anc = list(range(offset, offset + m))
        offset += m
        q = list(range(offset, offset + 1))
        offset += 1

        return {
            "nodes": nodes,
            "clauses": clauses,
            "card": card,
            "buffer": buffer,
            "carry": carry,
            "inf": inf,
            "anc": anc,
            "q": q,
        }

    # ------------------------------------------------------------------
    # QMFMixin
    # ------------------------------------------------------------------

    def get_grover_oracle(self, threshold=None) -> QCircuit:
        """
        Builds the phase oracle marking valid vertex covers below threshold.

        Args:
            threshold: maximum allowed cover size (exclusive).
                       If None, marks all valid vertex covers regardless of size.

        Returns:
            QCircuit implementing the phase oracle.
            Flips qubit q iff the node register encodes a valid vertex cover
            of size strictly less than threshold.
        """
        if threshold is None:
            threshold = self.n_nodes  # accept all valid covers

        qc = QCircuit(
            self.num_qubits, name=f"OracleVC_t{threshold}"
        )
        reg = self._register_layout()

        nodes = reg["nodes"]
        clauses = reg["clauses"]
        card = reg["card"]
        buffer = reg["buffer"]
        carry = reg["carry"]
        inf = reg["inf"]
        anc = reg["anc"]
        q = reg["q"][0]

        # ------------------------------------------------------------------
        # Phase 1: edge coverage — for each edge (u,v): clause_k |= (u OR v)
        # ------------------------------------------------------------------
        for k, (u, v) in enumerate(self.edges):
            node_u = nodes[u - 1]  # 1-indexed to 0-indexed
            node_v = nodes[v - 1]

            # Mark the "neither covered" state: flip both, MCX, flip result, unflip
            qc.x(node_u)
            qc.x(node_v)
            qc.mcx([node_u, node_v], clauses[k])
            qc.x(clauses[k])  # invert: clause = 1 iff at least one is in cover
            qc.x(node_u)
            qc.x(node_v)

        qc.barrier()

        # ------------------------------------------------------------------
        # Phase 2: cardinality check — count(nodes) <= threshold
        # ------------------------------------------------------------------
        apply_popcount(qc, carry, nodes, card, buffer + [anc[0]])
        encode(qc, threshold, buffer)
        apply_leq(qc, carry, card[: len(buffer)], buffer, inf[0])

        # ------------------------------------------------------------------
        # Phase 3: AND clauses + inf → flip q (the Grover phase qubit)
        # ------------------------------------------------------------------
        all_controls = clauses + inf
        qc.mcx(all_controls, q, anc)

        # ------------------------------------------------------------------
        # Phase 4: uncompute phases 2 and 1
        # ------------------------------------------------------------------
        apply_leq(qc, carry, card[: len(buffer)], buffer, inf[0])
        encode(qc, threshold, buffer)
        apply_un_popcount(qc, carry, nodes, card, buffer + [anc[0]])

        qc.barrier()

        for k, (u, v) in reversed(list(enumerate(self.edges))):
            node_u = nodes[u - 1]
            node_v = nodes[v - 1]
            qc.x(node_u)
            qc.x(node_v)
            qc.mcx([node_u, node_v], clauses[k])
            qc.x(clauses[k])
            qc.x(node_u)
            qc.x(node_v)

        qc.barrier()

        return qc

    def get_state_preparation(self) -> QCircuit:
        """
        Prepares the uniform superposition over node qubits only.
        Ancilla and output qubits start in |0⟩.

        Returns:
            QCircuit with H applied to all node qubits.
        """
        qc = QCircuit(
            self.num_qubits,
            num_clbits=self.n_nodes,
            name="StatePrepVC",
        )
        reg = self._register_layout()

        for q in reg["nodes"]:
            qc.h(q)
        return qc

    # ------------------------------------------------------------------
    # Classical helpers
    # ------------------------------------------------------------------

    def cost(self, bitstring: str) -> int:
        """
        Returns the size of the vertex cover encoded in a bitstring.

        Args:
            bitstring: string of '0'/'1', one character per node.
                       Index 0 = node 1.

        Returns:
            Number of nodes selected (sum of bits).
        """
        return sum(int(b) for b in bitstring[: self.n_nodes])

    @property
    def num_decision_variables(self) -> int:
        return self.n_nodes

    def decode(self, bitstring: str) -> str:
        """Node-register part of a bitstring ('1' = node in the cover)."""
        return bitstring[: self.n_nodes]

    def format_solution(self, bitstring: str) -> str:
        """Cover as a list of 1-indexed nodes."""
        cover = [i + 1 for i, b in enumerate(bitstring[: self.n_nodes]) if b == "1"]
        valid = "" if self.is_feasible(bitstring, None) else "  (not a cover)"
        return f"{cover}{valid}"

    def is_feasible(self, bitstring: str, threshold) -> bool:
        """
        Checks whether a bitstring encodes a valid vertex cover below threshold.

        Args:
            bitstring: string of '0'/'1', one character per node.
            threshold: maximum allowed cover size (exclusive).
                       If None, only checks coverage validity.

        Returns:
            True iff every edge is covered and cover size < threshold.
        """
        cover_size = self.cost(bitstring)
        if threshold is not None and cover_size >= threshold:
            return False
        for u, v in self.edges:
            if bitstring[u - 1] == "0" and bitstring[v - 1] == "0":
                return False
        return True

    def solve_exactly(self) -> dict:
        """
        Minimum vertex cover by enumeration (2^n_nodes candidates).

        Returns:
            {"solution": bitstring of the optimal cover, "cost": its size}.
        """
        for size in range(self.n_nodes + 1):
            for cover in itertools.combinations(range(self.n_nodes), size):
                bits = "".join("1" if i in cover else "0" for i in range(self.n_nodes))
                if self.is_feasible(bits, None):
                    return {"solution": bits, "cost": size}
        raise RuntimeError("No vertex cover found.")  # unreachable: all nodes cover

    # ------------------------------------------------------------------
    # ILPMixin
    # ------------------------------------------------------------------

    def get_ilp_model(self):
        """min sum(x) s.t. x_u + x_v >= 1 for every edge (u, v)."""
        pyo = require("pyomo.environ", "ilp", feature="VertexCoverProblem.get_ilp_model")
        model = pyo.ConcreteModel("VertexCover")
        nodes = range(1, self.n_nodes + 1)
        model.x = pyo.Var(nodes, domain=pyo.Binary)
        model.objective = pyo.Objective(expr=sum(model.x[i] for i in nodes), sense=pyo.minimize)
        model.cover = pyo.ConstraintList()
        for u, v in self.edges:
            model.cover.add(model.x[u] + model.x[v] >= 1)
        return model

    def decode_ilp_solution(self, variables: dict) -> str:
        """ILP variable values ({"x_i": value}, or Pyomo's "x[i]") -> cover bitstring."""

        def value(i):
            return variables.get(f"x_{i}", variables.get(f"x[{i}]", 0))

        return "".join("1" if round(value(i)) == 1 else "0" for i in range(1, self.n_nodes + 1))

    def draw_solution(
        self,
        solution: str,
        filepath: str = "./img/vc_solution.png",
        optimal_solution: str | None = None,
    ):
        """
        Draw the graph with the cover's nodes highlighted (orange); nodes of
        `optimal_solution` get a green outline.
        """
        plt = require("matplotlib.pyplot", "tsp", feature="VertexCoverProblem.draw_solution")
        nx = require("networkx", "tsp", feature="VertexCoverProblem.draw_solution")
        graph = nx.Graph()
        graph.add_nodes_from(range(1, self.n_nodes + 1))
        graph.add_edges_from(self.edges)
        colors = [
            "tab:orange" if solution[i - 1] == "1" else "lightgray" for i in graph.nodes
        ]
        edgecolors = [
            "green" if optimal_solution and optimal_solution[i - 1] == "1" else "black"
            for i in graph.nodes
        ]
        fig, ax = plt.subplots(figsize=(5, 4))
        nx.draw(
            graph,
            nx.spring_layout(graph, seed=0),
            ax=ax,
            with_labels=True,
            node_color=colors,
            edgecolors=edgecolors,
            linewidths=2,
        )
        ax.set_title(f"Vertex cover {self.format_solution(solution)}")
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        fig.savefig(filepath, bbox_inches="tight")
        plt.close(fig)
        print(f"Solution saved to {filepath}")
