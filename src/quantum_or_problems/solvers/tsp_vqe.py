"""
quantum_or_problems/solvers/tsp_vqe.py

Plain sampling-based VQE (SampledVQE: energy = mean sampled tour cost) on
one TSP instance with a chosen encoding and optimizer, compared with the
optimum (known from --opt-file, or computed with --optimum exact|ilp).

    qor solve tsp-vqe --size 6 --encoding miller --optimum exact
    qor solve tsp-vqe --size 8 --encoding miller --optimizer parameter_shift --lr 0.05 --iters 200
    qor solve tsp-vqe --size 8 --encoding miller --optimizer cobyla --iters 500
    qor solve tsp-vqe --file instances/burma14.tsp --opt-file instances/burma14.opt.tour --encoding miller
    qor solve tsp-vqe --size 6 --encoding miller94 --decoding quantum   # decoding in the circuit
"""

from quantum_or_lib.algorithms import SampledVQE
from quantum_or_lib.core.output import OutputLevel

from quantum_or_problems.experiments.tsp import VQE_OPTIMIZERS, vqe_optimizer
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

DESCRIPTION = "Plain sampling-based VQE on one TSP instance."


def add_args(parser):
    add_instance_args(parser)
    add_run_args(parser)
    parser.add_argument("--encoding", default="lehmer", choices=TSPEncoding.available())
    add_decoding_arg(parser)
    parser.add_argument("--optimizer", default="parameter_shift", choices=VQE_OPTIMIZERS,
                        help="parameter_shift: gradient descent, parameter-shift gradients; "
                             "cobyla: gradient-free.")
    parser.add_argument("--lr", type=float, default=0.1, help="Learning rate of parameter_shift.")
    parser.add_argument("--iters", type=int, default=100, help="Max optimizer iterations.")
    parser.add_argument("--shots", type=int, default=100, help="Shots per circuit.")
    parser.add_argument("--p", type=int, default=1, help="Ansatz layers.")


def run(args):
    level = OutputLevel(args.output)

    problem = TSPProblem.load(
        size=args.size, seed=args.seed, file=args.file, opt_file=args.opt_file, encoding=args.encoding,
        decoding=args.decoding,
    )
    print(f"{problem.instance_id}: {problem.n_cities} cities, {problem.encoding.label} encoding, "
          f"{problem.num_qubits} qubits ({problem.num_decision_qubits} measured)")

    exact = optimum(problem, args)

    algorithm = SampledVQE(
        problem=problem,
        runner=runner_from_args(args),
        optimizer=vqe_optimizer(args.optimizer, args.lr),
    )
    result = algorithm.run(
        p=args.p,
        max_eval=args.iters,
        num_shots=args.shots,
        output_level=level,
    )

    tour = problem.decode(result.final_best_bitstring)
    label = f"SampledVQE-{args.optimizer}-{problem.encoding.label}"
    report(problem, label, result, tour, exact, args)
