"""
scripts/solve_tsp_2opt_fvqe.py

Solve a TSP instance using TSP2OptFVQE (truncated group encoding + 2-opt
between FVQE rounds). Compares with exact solution.

Usage:
    python scripts/solve_tsp_2opt_fvqe.py --size 8 --rounds 5 --iters 100 --local
"""

import argparse
import os

from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.runners import AerRunner, NumpyFastRunner

from quantum_or_problems.problems.travelling_salesman.algorithms.iterative_fvqe import (
    IterativeFVQE,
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


def parse_args():
    parser = argparse.ArgumentParser(description="TSP 2-opt + FVQE Solver")

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--size", type=int, help="Generate a random instance of this size (8 or 16)."
    )
    source.add_argument("--file", type=str, help="Path to a TSPLIB .tsp file.")
    parser.add_argument("--encoding", required=True, choices=list(ENCODINGS.keys()))

    parser.add_argument("--runner", default="numpy", choices=list(RUNNER.keys()))
    parser.add_argument(
        "--rounds", type=int, default=5, help="Number of FVQE/2-opt rounds."
    )
    parser.add_argument(
        "--iters", type=int, default=100, help="Max FVQE iterations per round."
    )
    parser.add_argument("--shots", type=int, default=100, help="Measurement shots.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument(
        "--tol", type=float, default=None, help="Plateau tolerance (early stop)."
    )
    parser.add_argument(
        "--patience", type=int, default=10, help="Plateau detection window."
    )
    parser.add_argument(
        "--output", default="compact", choices=["compact", "verbose", "debug"]
    )
    return parser.parse_args()


def main():
    args = parse_args()
    level = OutputLevel(args.output)
    encoding = ENCODINGS[args.encoding]
    os.makedirs("./img", exist_ok=True)

    runner = RUNNER[args.runner]()

    if encoding == GroupEncoding:
        encoding = GroupEncoding(args.size)
    else:
        encoding = encoding()

    if args.file:
        problem = TSPProblem.from_file(args.file, encoding=encoding)
        print(f"Loaded : {args.file}")
    else:
        n_cities = args.size
        problem = TSPProblem.generate_instance(
            n_cities=n_cities,
            encoding=encoding,
            seed=args.seed,
            min_coord=0,
            max_coord=1,
        )
        print(f"Generated: {n_cities}-city random instance (seed={args.seed})")

    print(f"\nProblem  : {problem.name}")
    print(f"Cities   : {problem.n_cities}")
    print(f"Encoding : truncated_group  ({problem.num_qubits} qubits)")
    print(f"Distance matrix:\n{problem.distance_matrix}")

    # Exact solution
    exact = problem.solve_ilp(output_level=level, solver_name="appsi_highs")

    algorithm = IterativeFVQE(
        problem=problem, runner=runner, round_improvement_base="best_sol"
    )

    result = algorithm.run(
        n_rounds=args.rounds,
        p=1,
        max_eval=args.iters,
        num_shots=args.shots,
        tol=args.tol,
        patience=args.patience,
        output_level=level,
    )

    # Results
    tour = algorithm.decode(result.final_best_bitstring)
    cost = problem.cost(tour)
    gap = problem.tour_gap(tour, exact["cost"])

    print("\n=== COMPARISON ===")
    print(f"{'':20s}  {'Exact':>10}  {'2opt+FVQE':>10}")
    print(f"{'─' * 44}")
    print(f"{'Cost':20s}  {round(exact['cost'], 2):>10}  {round(cost, 2):>10}")
    print(f"{'Gap (%)':20s}  {'0.00':>10}  {gap:>10.2f}")
    print(
        f"{'Optimal reached':20s}  {exact['is_optimal']!s:>10}  {cost == exact['cost']!s:>10}"
    )

    print(f"\nOptimal Tour : {problem.format_solution(exact['tour'])}")
    print(f"\nTour : {problem.format_solution(tour)}")

    reponse = input("\n> Draw best solution found ? (y/N) : ").strip().lower()
    if reponse in ["y", "yes", "o", "oui"]:
        problem.draw_solution(
            tour,
            filepath="./img/tsp_2opt_fvqe_solution.png",
            optimal_tour=exact["tour"],
        )


if __name__ == "__main__":
    main()
