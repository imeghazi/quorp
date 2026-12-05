"""
quantum_or_problems/solvers/tsp_qaoa.py

QAOA on one TSP instance (one-hot encoding, (n-1)^2 qubits, so keep n <= 5),
compared with the optimum (--optimum exact|ilp).

    qor solve tsp-qaoa --size 4 --p 2 --optimum exact
    qor solve tsp-qaoa --size 4 --p 3 --iters 200 --shots 2048 --seed 42
    qor solve tsp-qaoa --size 5 --runner aer_mps --draw img/qaoa.png
"""

from quantum_or_lib.algorithms import QAOA
from quantum_or_lib.core.output import OutputLevel

from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem
from quantum_or_problems.solvers._common import (
    add_instance_args,
    add_run_args,
    optimum,
    report,
    runner_from_args,
)

DESCRIPTION = "QAOA on one TSP instance (one-hot encoding)."


def add_args(parser):
    add_instance_args(parser)
    add_run_args(parser)
    parser.add_argument("--p", type=int, default=1, help="QAOA layers.")
    parser.add_argument("--iters", type=int, default=100, help="Max optimizer iterations.")
    parser.add_argument("--shots", type=int, default=1024, help="Shots per circuit.")


def run(args):
    level = OutputLevel(args.output)

    problem = TSPProblem.load(size=args.size, seed=args.seed, file=args.file, opt_file=args.opt_file, encoding="one_hot")
    print(f"{problem.instance_id}: {problem.n_cities} cities, {problem.num_qubits} qubits")

    exact = optimum(problem, args)

    # Default optimizer: COBYLA. Pass optimizer=... to QAOA to change it.
    algorithm = QAOA(problem=problem, runner=runner_from_args(args))
    result = algorithm.run(
        p=args.p,
        max_eval=args.iters,
        num_shots=args.shots,
        output_level=level,
    )

    # A one-hot bitstring may not encode a valid tour.
    tour = problem.decode(result.final_best_bitstring)
    report(problem, f"QAOA-p{args.p}", result, tour, exact, args)
