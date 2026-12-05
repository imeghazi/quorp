"""
quantum_or_problems/solvers/vc.py

Minimum Vertex Cover with Quantum Minimum Finding (Durr-Hoyer Grover
search), compared with the minimum (--optimum exact|ilp).

The oracle needs 2n + 2m + 2k + 4 qubits (n nodes, m edges,
k = ceil(log2 n) + 1): 36 for the default graph, so it runs on Aer's
matrix-product-state simulator by default; --path N builds a smaller
path graph (N = 4: 20 qubits) that the numpy runner handles.

    qor solve vc                                   # default 6-node graph, aer_mps
    qor solve vc --path 4 --runner numpy --optimum exact
    qor solve vc --path 4 --runner numpy --shots 50 --draw img/vc.png
"""

from quantum_or_lib.algorithms import QMF
from quantum_or_lib.core.output import OutputLevel

from quantum_or_problems.problems.vertex_cover.problem import VertexCoverProblem
from quantum_or_problems.solvers._common import add_run_args, optimum, report, runner_from_args

DESCRIPTION = "Vertex Cover with Quantum Minimum Finding."

# Default instance (nodes are 1-indexed).
N_NODES = 6
EDGES = [(1, 2), (1, 3), (1, 6), (2, 3), (2, 5), (3, 4), (3, 5), (4, 1), (4, 6)]


def add_args(parser):
    parser.add_argument("--path", type=int, metavar="N",
                        help="Use the path graph 1-2-...-N instead of the default graph.")
    parser.add_argument("--shots", type=int, default=100, help="Shots per circuit.")
    add_run_args(parser, runner="aer_mps")


def run(args):
    level = OutputLevel(args.output)

    if args.path:
        problem = VertexCoverProblem.path_graph(args.path)
    else:
        problem = VertexCoverProblem(n_nodes=N_NODES, edges=EDGES, instance_id="default6")
    print(f"{problem.instance_id}: {problem.n_nodes} nodes, {problem.n_edges} edges, "
          f"{problem.num_qubits} qubits")

    exact = optimum(problem, args)

    algorithm = QMF(
        problem=problem,
        runner=runner_from_args(args),
        feasibility_fn=problem.is_feasible,
    )
    # Start at "every node": any cover strictly smaller improves.
    result = algorithm.run(
        initial_threshold=problem.n_nodes,
        num_shots=args.shots,
        output_level=level,
    )

    cover = problem.decode(result.final_best_bitstring)
    report(problem, "QMF", result, cover, exact, args)
