"""
scripts/solve_tsp.py

Solve a single TSP instance using FVQE with a chosen encoding.
Compares with exact dynamic programming solution.

Usage:
    python scripts/solve_tsp.py --size 4 --encoding lehmer --iters 100 --local
    python scripts/solve_tsp.py --file instances/tsp/berlin52.tsp --encoding lehmer --iters 100 --local
    python scripts/solve_tsp.py --size 4 --encoding gray_trotter --iters 50 --local --output verbose
    python scripts/solve_tsp.py --size 4 --encoding lehmer --iters 100 --remote --token YOUR_TOKEN
"""

import argparse
import os
from datetime import datetime

from quantum_or_lib.algorithms import FVQE
from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.runners import (
    AerRunner,
    NumpyFastRunner,
)

from quantum_or_problems.problems.travelling_salesman.encodings import (
    GrayTrotterEncoding,
    GroupEncoding,
    LehmerEncoding,
    MillerEncoding,
    OneHotEncoding,
)
from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem

ENCODINGS = {
    "one_hot": OneHotEncoding,
    "lehmer": LehmerEncoding,
    "gray_trotter": GrayTrotterEncoding,
    "group": GroupEncoding,
    "miller": MillerEncoding,
}

RUNNER = {
    "aer": AerRunner,
    "numpy": NumpyFastRunner,
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="TSP FVQE Solver")

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--size", type=int, help="Generate a random instance of this size."
    )
    source.add_argument("--file", type=str, help="Path to a TSPLIB .tsp file.")

    parser.add_argument("--encoding", required=True, choices=list(ENCODINGS.keys()))
    parser.add_argument("--runner", default="numpy", choices=list(RUNNER.keys()))
    parser.add_argument(
        "--iters", type=int, default=100, help="FVQE iterations (default: 100)."
    )
    parser.add_argument(
        "--shots", type=int, default=100, help="Measurement shots (default: 100)."
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Random seed for instance generation."
    )
    parser.add_argument(
        "--max-threads",
        type=int,
        default=0,
        help="Maximum number of threads (aer only)",
    )
    parser.add_argument(
        "--max-memory",
        type=int,
        default=0,
        help="Maximum size of memory usage (aer only)",
    )

    parser.add_argument(
        "--output", default="compact", choices=["compact", "verbose", "debug"]
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = parse_args()
    level = OutputLevel(args.output)
    encoding = ENCODINGS[args.encoding]
    os.makedirs("./img", exist_ok=True)

    if args.runner == "aer":
        runner = AerRunner(
            max_parallel_threads=args.max_threads, max_memory_mb=args.max_memory
        )
    else:
        runner = RUNNER[args.runner]()

    if encoding == GroupEncoding:
        encoding = GroupEncoding(args.size)
    else:
        encoding = encoding()
    # Problem
    if args.file:
        problem = TSPProblem.from_file(args.file, encoding=encoding)
        print(f"Loaded : {args.file}")
    else:
        problem = TSPProblem.generate_instance(
            n_cities=args.size,
            encoding=encoding,
            seed=args.seed,
            min_coord=0,
            max_coord=1,
        )
        print(f"Generated: {args.size}-city random instance (seed={args.seed})")

    print(f"\nProblem  : {problem.name}")
    print(f"Cities   : {problem.n_cities}")
    print(f"Encoding : {args.encoding}  ({problem.num_qubits} qubits)")
    print(f"Distance matrix:\n{problem.distance_matrix}")

    # Exact solution

    exact = problem.solve_ilp(output_level=level)

    algorithm = FVQE(problem=problem, runner=runner)

    from quantum_or_problems.ansatz.ansatz_test import (
        one_layer_brickwork_ansatz,
        two_layer_brickwork_ansatz,
    )

    circuit = FVQE.build_circuit()
    print(circuit.native)

    result = algorithm.run(
        p=1,
        max_eval=args.iters,
        num_shots=args.shots,
        output_level=level,
        ansatz=two_layer_brickwork_ansatz,
    )

    # Results
    tour = problem.decode(result.best_bitstring)
    cost = problem.cost(tour)
    gap = problem.tour_gap(tour, exact["cost"])

    print("\n=== COMPARISON ===")
    print(f"{'':20s}  {'Exact':>10}  {'FVQE':>10}")
    print(f"{'─' * 44}")
    print(f"{'Cost':20s}  {exact['cost']:>10}  {cost:>10}")
    print(f"{'Gap (%)':20s}  {'0.00':>10}  {gap:>10.2f}")
    print(
        f"{'Optimal reached':20s}  {str(exact['is_optimal']):>10}  {str(cost == exact['cost']):>10}"
    )

    print(f"\nFVQE tour : {problem.format_solution(tour)}")

    reponse = input("\n> Export results as CSV ? (y/n) : ").strip().lower()
    if reponse in ["y", "yes", "o", "oui"]:
        ts_file = datetime.now().strftime("%Y-%m-%d_%Hh%M")
        nom_fichier = f"solve_tsp_{ts_file}.csv"
        chemin_complet = os.path.join("experiments", nom_fichier)

        os.makedirs("experiments", exist_ok=True)

        instance_info = args.file or args.seed

        result.to_csv(
            filepath=chemin_complet,
            metadata={
                "instance_id": instance_info,
                "problem": "TSP",
                "algo": algorithm.__class__.__name__,
                "nodes": problem.n_cities,
                "optimal_solution": exact["cost"],
                "gap_to_opt": gap,
            },
        )

    reponse = input("\n> Draw best solution found ? (y/n) : ").strip().lower()
    if reponse in ["y", "yes", "o", "oui"]:
        problem.draw_solution(
            tour,
            filepath="./img/tsp_solution.png",
            optimal_tour=exact["tour"],
        )


if __name__ == "__main__":
    main()
