"""
quantum_or_problems/solvers/cvrptw.py

Capacitated Vehicle Routing with Time Windows by Quantum Minimum Finding
(Durr-Hoyer Grover search), compared with the optimum: --optimum exact
(enumeration) or --optimum ilp (arc formulation, HiGHS through Pyomo).

The default instance is the historical 3-customer one (capacity 4, demands
2, 1, 2, windows [0,2], [1,3], [2,3]): 8 decision qubits, 83 qubits in all.
The numpy runner simulates it on its sparse statevector (auto-detected: the
state never holds more than 2^9 basis states), a whole run in about a
second; 4 customers (11 decision qubits, ~120 qubits) in a few seconds.
Aer MPS works too but takes far longer (long-range gates, bond dimension
up to 2^8). --size N --seed S builds a random instance.

    qor solve cvrptw --optimum exact                # default instance, numpy (sparse)
    qor solve cvrptw --size 4 --seed 1 --optimum ilp
    qor solve cvrptw --optimum exact --draw img/cvrptw.png
    qor solve cvrptw --size 4 --seed 1 --shots 200
"""

import numpy as np
from quantum_or_lib.algorithms import QMF
from quantum_or_lib.core.output import OutputLevel

from quantum_or_problems.problems.cvrptw.problem import CVRPTWProblem
from quantum_or_problems.solvers._common import add_run_args, optimum, report, runner_from_args

DESCRIPTION = "CVRP with time windows by Quantum Minimum Finding."

# Default instance: node 0 = depot; travel time = cost = Euclidean distance
# rounded up: [[0, 1, 2, 3], [1, 0, 1, 2], [2, 1, 0, 1], [3, 2, 1, 0]].
COORDINATES = [(0, 0), (1, 0), (2, 0), (2, 1)]
DEMANDS = [2, 1, 2]
TIME_WINDOWS = [(0, 2), (1, 3), (2, 3)]
CAPACITY = 4


def default_instance() -> CVRPTWProblem:
    xy = np.array(COORDINATES)
    travel = np.ceil(np.linalg.norm(xy[:, None] - xy[None, :], axis=-1) - 1e-9).astype(int)
    return CVRPTWProblem(
        travel_time=travel,
        demands=DEMANDS,
        time_windows=TIME_WINDOWS,
        capacity=CAPACITY,
        coordinates=COORDINATES,
        instance_id="cvrptw3_default",
    )


def add_args(parser):
    parser.add_argument("--size", type=int, help="Number of customers of a random instance.")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the random instance.")
    parser.add_argument("--shots", type=int, default=100, help="Shots per circuit.")
    parser.add_argument("--seed-qmf", type=int, default=None,
                        help="Seed of the Grover iteration draws (default: random).")
    add_run_args(parser, runner="numpy")


def run(args):
    import random

    if args.seed_qmf is not None:
        random.seed(args.seed_qmf)
    level = OutputLevel(args.output)
    problem = CVRPTWProblem.random(args.size, seed=args.seed) if args.size else default_instance()
    print(f"{problem.instance_id}: {problem.n_customers} customers, capacity {problem.capacity}, "
          f"{problem.num_decision_qubits} decision qubits, {problem.num_qubits} qubits")

    exact = optimum(problem, args)

    algorithm = QMF(problem=problem, runner=runner_from_args(args), feasibility_fn=problem.is_feasible)
    # Above the largest possible cost: the first round accepts any feasible solution.
    result = algorithm.run(
        initial_threshold=problem.max_cost + 1,
        num_shots=args.shots,
        output_level=level,
    )

    routes = problem.decode(result.final_best_bitstring) if result.final_best_bitstring else None
    report(problem, "QMF", result, routes, exact, args)
