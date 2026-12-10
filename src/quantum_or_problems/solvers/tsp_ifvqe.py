"""
quantum_or_problems/solvers/tsp_ifvqe.py

IterativeFVQE (FVQE rounds with 2-opt moves applied between rounds) on one
TSP instance, compared with the optimum (--opt-file, or --optimum exact|ilp).

    qor solve tsp-ifvqe --size 8 --encoding lehmer --rounds 5 --optimum ilp
    qor solve tsp-ifvqe --size 8 --encoding truncated_group --tol 0.01 --patience 20
    qor solve tsp-ifvqe --file instances/laposte_pic.tsp --encoding miller --draw img/ifvqe.png
"""

from quantum_or_lib.core.output import OutputLevel

from quantum_or_problems.problems.travelling_salesman.algorithms.iterative_fvqe import (
    IterativeFVQE,
)
from quantum_or_problems.problems.travelling_salesman.encodings import TSPEncoding
from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem
from quantum_or_problems.solvers._common import (
    add_decoding_arg,
    add_instance_args,
    add_run_args,
    optimum,
    report,
    runner_from_args,
)

DESCRIPTION = "IterativeFVQE (FVQE + 2-opt rounds) on one TSP instance."


def add_args(parser):
    add_instance_args(parser)
    add_run_args(parser)
    parser.add_argument("--encoding", default="lehmer", choices=TSPEncoding.available())
    add_decoding_arg(parser)
    parser.add_argument("--rounds", type=int, default=5, help="FVQE / 2-opt rounds.")
    parser.add_argument("--iters", type=int, default=100, help="Max FVQE iterations per round.")
    parser.add_argument("--shots", type=int, default=100, help="Shots per circuit.")
    parser.add_argument("--p", type=int, default=1, help="Ansatz layers.")
    parser.add_argument("--tol", type=float, default=None, help="Plateau tolerance (early stop).")
    parser.add_argument("--patience", type=int, default=10, help="Plateau detection window.")
    parser.add_argument("--plateau", default="energy", choices=["energy", "best"],
                        help="Plateau watches the mean energy (default) or the best cost found.")
    parser.add_argument("--round-patience", type=int, default=None,
                        help="Stop after this many rounds without a better overall best.")
    parser.add_argument("--max-total-iters", type=int, default=None,
                        help="Cap on FVQE iterations summed over all rounds.")
    parser.add_argument("--improvement-base", default="best_sol",
                        choices=["best_sol", "sample", "random"],
                        help="Move between rounds: best-improving 2-opt on the round's best "
                             "tour (best_sol, default), best average gain over the final "
                             "sample (sample) or a random 2-opt move (random).")


def run(args):
    level = OutputLevel(args.output)

    problem = TSPProblem.load(
        size=args.size, seed=args.seed, file=args.file, opt_file=args.opt_file, encoding=args.encoding,
        decoding=args.decoding,
    )
    print(f"{problem.instance_id}: {problem.n_cities} cities, "
          f"{problem.encoding.label} encoding, {problem.num_qubits} qubits")

    exact = optimum(problem, args)

    algorithm = IterativeFVQE(
        problem=problem,
        runner=runner_from_args(args),
        round_improvement_base=args.improvement_base,
    )
    result = algorithm.run(
        n_rounds=args.rounds,
        p=args.p,
        max_eval=args.iters,
        num_shots=args.shots,
        tol=args.tol,
        patience=args.patience,
        plateau=args.plateau,
        round_patience=args.round_patience,
        max_total_iters=args.max_total_iters,
        output_level=level,
    )

    # The 2-opt moves change the meaning of bitstrings: decode with the algorithm.
    tour = algorithm.decode(result.final_best_bitstring)
    print(f"Stop: {result.extra['stop_reason']} after {result.extra['num_rounds_used']} rounds "
          f"(best at round {result.extra['best_round']}), "
          f"rounds: {result.extra['round_stop_reasons']}")
    report(problem, f"IterativeFVQE-{problem.encoding.label}", result, tour, exact, args)
