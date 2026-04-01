"""
scripts/solve_vertex_cover.py

Solve a single Vertex Cover instance using Grover QMF.
Compares with ILP exact solution.

Usage:
    python scripts/solve_vertex_cover.py --nodes 6 --shots 100 --output verbose
    python scripts/solve_vertex_cover.py --remote --token YOUR_TOKEN
"""

import os
import sys
import argparse

from quantum_or_lib.algorithms import Grover
from quantum_or_lib.runners import AerRunner, IBMRunner
from quantum_or_lib.core.output import OutputLevel

from quantum_or_problems.problems.vertex_cover.problem import VertexCoverProblem


# ---------------------------------------------------------------------------
# Instance
# ---------------------------------------------------------------------------

N_NODES = 6
EDGES = [
    (1, 2),
    (1, 3),
    (1, 6),
    (2, 3),
    (2, 5),
    (3, 4),
    (3, 5),
    (4, 1),
    (4, 6),
]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="Quantum Vertex Cover Solver")
    parser.add_argument("--nodes", type=int, default=N_NODES)
    parser.add_argument("--shots", type=int, default=100)
    parser.add_argument(
        "--output", default="compact", choices=["compact", "verbose", "debug"]
    )
    parser.add_argument("--remote", action="store_true")
    parser.add_argument("--token", type=str, default=None)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = parse_args()
    level = OutputLevel(args.output)
    os.makedirs("./img", exist_ok=True)

    # Runner
    if args.remote:
        if not args.token:
            sys.exit("--token required with --remote.")
        runner = IBMRunner(token=args.token)
        print(f"Backend: IBM — {runner.backend_name}")
    else:
        runner = AerRunner(method="matrix_product_state")
        print("Backend: Aer MPS simulator")

    # Problem
    problem = VertexCoverProblem(
        n_nodes=args.nodes,
        edges=EDGES,
        backend="qiskit",
    )
    print(f"\nProblem  : {problem.name}")
    print(f"Nodes    : {problem.n_nodes}  |  Edges: {problem.n_edges}")
    print(f"Qubits   : {problem.num_qubits}  (decision: {problem.num_decision_qubits})")

    # ILP ground truth
    print("\n[ILP — exact solution]")
    classical = problem.solve_ilp(output_level=level)
    print(f"Status   : {classical['status']}")
    print(f"Cover    : {classical['decoded']}")
    print(f"Size     : {int(classical['objective'])}")
    print(f"Time     : {classical['solve_time']:.4f}s")

    # Grover
    algorithm = Grover(
        problem=problem,
        runner=runner,
        cost_fn=problem.cost,
        feasibility_fn=problem.is_feasible,
    )

    result = algorithm.run(
        initial_threshold=args.nodes,
        num_shots=args.shots,
        output_level=level,
    )

    # Comparison
    print("\n=== COMPARISON ===")
    print(f"{'':20s}  {'ILP':>10}  {'Grover':>10}")
    print(f"{'─' * 44}")
    print(
        f"{'Cover size':20s}  {int(classical['objective']):>10}  {int(result.best_cost):>10}"
    )
    print(
        f"{'Reached optimal':20s}  {'—':>10}  {str(abs(result.best_cost - classical['objective']) < 1e-6):>10}"
    )
    print(f"{'Improvements':20s}  {'—':>10}  {len(result.energy_history):>10}")

    if result.best_bitstring:
        cover = [
            i + 1 for i, b in enumerate(result.best_bitstring[: args.nodes]) if b == "1"
        ]
        print(f"\nGrover cover : {cover}")
        problem.draw_solution(cover, filepath="./img/vc_solution.png")


if __name__ == "__main__":
    main()
