"""
scripts/solve_tsp_qaoa.py

Solve a single TSP instance using QAOA.
Compares with exact ILP solution.

Usage:
    python scripts/solve_tsp_qaoa.py --size 4 --p 2 --iters 100
    python scripts/solve_tsp_qaoa.py --size 4 --p 3 --iters 200 --shots 2048 --seed 42
    python scripts/solve_tsp_qaoa.py --file instances/tsp/berlin52.tsp --p 1 --iters 100
"""

import os
import argparse
from datetime import datetime
from scipy.optimize import minimize

from quantum_or_lib.algorithms import QAOA
from quantum_or_lib.runners import (
    AerRunner,
    NumpyFastRunner,
    MyQlmRunner,
    PennyLaneRunner,
    MatchaRunner,
)
from quantum_or_lib.core.output import OutputLevel

from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem
from quantum_or_problems.problems.travelling_salesman.encodings import OneHotEncoding


def parse_args():
    parser = argparse.ArgumentParser(description="TSP QAOA Solver")

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--size", type=int, help="Generate a random instance of this size."
    )
    source.add_argument("--file", type=str, help="Path to a TSPLIB .tsp file.")

    parser.add_argument(
        "--p", type=int, default=1, help="Number of QAOA layers (default: 1)."
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=100,
        help="Max optimizer iterations (default: 100).",
    )
    parser.add_argument(
        "--shots", type=int, default=1024, help="Measurement shots (default: 1024)."
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Random seed for instance generation."
    )
    parser.add_argument(
        "--output", default="compact", choices=["compact", "verbose", "debug"]
    )

    return parser.parse_args()


def main():
    args = parse_args()
    level = OutputLevel(args.output)
    os.makedirs("./img", exist_ok=True)

    # Runner
    # runner = AerRunner()
    runner = NumpyFastRunner()
    # runner = MyQlmRunner()
    # runner = PennyLaneRunner()

    print(f"Backend: {runner.__class__.__name__}")

    # Problem
    encoding = OneHotEncoding()
    if args.file:
        problem = TSPProblem.from_file(args.file, encoding=encoding)
        print(f"Loaded : {args.file}")
    else:
        problem = TSPProblem.generate_instance(
            n_cities=args.size,
            encoding=encoding,
            seed=args.seed,
        )
        print(f"Generated: {args.size}-city random instance (seed={args.seed})")

    print(f"\nProblem  : {problem.name}")
    print(f"Cities   : {problem.n_cities}")
    print(f"Qubits   : {problem.num_qubits}")
    print(f"Distance matrix:\n{problem.distance_matrix}")

    # Exact solution
    exact = problem.solve_ilp(output_level=level)

    # QAOA
    algorithm = QAOA(
        problem=problem,
        runner=runner,
        optimizer=lambda f, x0, maxiter=None: minimize(
            f, x0, method="COBYLA", options={"maxiter": maxiter} if maxiter else {}
        ),
    )

    result = algorithm.run(
        p=args.p,
        num_shots=args.shots,
        state_prep=problem.uniform_superposition,
        num_iterations=args.iters,
        output_level=level,
    )

    # Results
    try:
        tour = problem.decode(result.best_bitstring)
        cost = problem.cost(tour)
        gap = problem.tour_gap(tour, exact["cost"])

    except:
        print("Error while trying to decode the result")
        tour = [-1] * problem.n_cities
        cost = float("inf")
        gap = float("inf")

    print("\n=== COMPARISON ===")
    print(f"{'':20s}  {'Exact':>10}  {'QAOA':>10}")
    print(f"{'─' * 44}")
    print(f"{'Cost':20s}  {exact['cost']:>10}  {cost:>10}")
    print(f"{'Gap (%)':20s}  {'0.00':>10}  {gap:>10.2f}")
    print(
        f"{'Optimal reached':20s}  {str(exact['is_optimal']):>10}  {str(cost == exact['cost']):>10}"
    )

    print(f"\nQAOA tour : {problem.format_solution(tour)}")

    reponse = input("\n> Export results as CSV ? (y/n) : ").strip().lower()
    if reponse in ["y", "yes", "o", "oui"]:
        ts_file = datetime.now().strftime("%Y-%m-%d_%Hh%M")
        chemin_complet = os.path.join("experiments", f"solve_tsp_qaoa_{ts_file}.csv")
        os.makedirs("experiments", exist_ok=True)

        instance_info = args.file or args.seed
        result.to_csv(
            filepath=chemin_complet,
            metadata={
                "instance_id": instance_info,
                "problem": "TSP",
                "algo": "QAOA",
                "p": args.p,
                "nodes": problem.n_cities,
                "optimal_solution": exact["cost"],
                "gap_to_opt": gap,
            },
        )

    reponse = input("\n> Draw best solution found ? (y/n) : ").strip().lower()
    if reponse in ["y", "yes", "o", "oui"]:
        problem.draw_solution(
            tour,
            filepath="./img/tsp_solution_qaoa.png",
            optimal_tour=exact["tour"],
        )


if __name__ == "__main__":
    main()
