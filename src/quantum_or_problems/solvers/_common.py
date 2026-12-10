"""
quantum_or_problems/solvers/_common.py

Problem-agnostic helpers of the solvers: command-line options, runner
selection, and the report against the exact optimum.

They rely only on the QuantumOptimizationProblem interface (solve_exactly,
solve_ilp, format_solution, draw_solution, num_qubits, instance_id, and the
optional known_optimum), so they serve every problem.

The optimum is never computed unless asked (--optimum exact|ilp): it can be
extremely long. A known optimum (e.g. --opt-file) is used for free. Building the instance stays in each solver, through the problem's
own class methods (TSPProblem.load, VertexCoverProblem.path_graph...).
"""

import argparse
import os

from quantum_or_lib.core.output import OutputLevel

from quantum_or_problems.experiments.runners import RUNNER_NAMES, make_runner


def add_instance_args(parser: argparse.ArgumentParser) -> None:
    """--size + --seed (random instance) or --file (+ --opt-file) (instance file)."""
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--size", type=int, help="Size of a random instance.")
    source.add_argument("--file", help="Instance file.")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the random instance (default: 0).")
    parser.add_argument("--opt-file", help="Known optimal solution of --file (e.g. TSPLIB .opt.tour).")


def add_decoding_arg(parser: argparse.ArgumentParser) -> None:
    """--decoding: classical (decode the measured qubits) or quantum (decode in the circuit)."""
    parser.add_argument("--decoding", default="classical", choices=["classical", "quantum"],
                        help="quantum: decode in the circuit and measure the tour "
                             "(encodings that support it, e.g. miller94).")


def add_run_args(parser: argparse.ArgumentParser, runner: str = "numpy") -> None:
    """--runner, --max-memory-mb, --output, --optimum, --save, --draw."""
    parser.add_argument("--runner", default=runner, choices=RUNNER_NAMES)
    parser.add_argument("--max-memory-mb", type=int, default=None, help="Aer runners only.")
    parser.add_argument("--output", default="compact", choices=[lvl.value for lvl in OutputLevel])
    parser.add_argument("--optimum", choices=["exact", "ilp"], default=None,
                        help="Compute the optimum to compare with (can be extremely long): "
                             "exact algorithm or ILP solver. Default: none, except a known "
                             "optimum (--opt-file).")
    parser.add_argument("--save", metavar="CSV", help="Append the result as a row to this CSV.")
    parser.add_argument("--draw", metavar="PNG", help="Draw the solution found (and the optimum).")


def runner_from_args(args):
    """Runner named by --runner (same names as experiment specs)."""
    spec = {"name": args.runner}
    if args.max_memory_mb is not None:
        spec["max_memory_mb"] = args.max_memory_mb
    return make_runner(spec)


def optimum(problem, args) -> dict | None:
    """
    The optimum to compare with ({"solution", "cost", "source", ...}):
    computed with --optimum (problem.solve_exactly() or problem.solve_ilp()),
    else the problem's known_optimum, else None.

    With both a computed and a known optimum, warns if their costs differ.

    Raises:
        NotImplementedError: if the problem does not define the method
            (no solve_ilp, or a solve_exactly that raises it).
    """
    known = getattr(problem, "known_optimum", None)
    if args.optimum is None:
        return known
    if args.optimum == "exact":
        result = problem.solve_exactly()
    elif hasattr(problem, "solve_ilp"):
        result = problem.solve_ilp()
    else:
        raise NotImplementedError(f"{type(problem).__name__} has no ILP model (ILPMixin).")
    # TSPProblem.solve_ilp already returns {"solution", "cost"}; the generic
    # ILPMixin.solve_ilp returns {"decoded", "objective"}.
    result = {
        **result,
        "solution": result.get("solution", result.get("decoded")),
        "cost": float(result.get("cost", result.get("objective"))),
        "source": args.optimum,
    }
    if known is not None and abs(result["cost"] - known["cost"]) > 1e-6 * max(1.0, abs(known["cost"])):
        print(f"Warning: {args.optimum} optimum {result['cost']:.6g} differs from the "
              f"{known['source']} ({known['cost']:.6g}).")
    return result


def report(problem, label: str, result, solution, exact: dict | None, args) -> None:
    """
    Print the solution found against the optimum, then --save / --draw.

    Args:
        problem:  the problem the algorithm ran on.
        label:    algorithm label, e.g. "FVQE-miller".
        result:   the algorithm's OptimizationResult.
        solution: decoded best solution (None if it did not decode).
        exact:    optimum() result, or None.
        args:     parsed arguments (add_run_args).
    """
    cost = result.final_best_cost
    print(f"\n=== {label} on {problem.instance_id} ({problem.num_qubits} qubits) ===")
    print(f"Found   : {problem.format_solution(solution) if solution is not None else 'nothing decodable'}")
    print(f"Cost    : {cost:.6g}")
    gap = None
    if exact is not None:
        shown = (
            problem.format_solution(exact["solution"])
            if exact.get("solution") is not None
            else "(tour not known)"
        )
        print(f"Optimum : {shown}  ({exact.get('source', 'exact')})")
        print(f"Cost    : {exact['cost']:.6g}")
        if solution is not None and exact["cost"]:
            gap = (cost / exact["cost"] - 1) * 100
            print(f"Gap     : {gap:.2f} %")

    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        result.to_csv(
            filepath=args.save,
            metadata={
                "algorithm": label,
                "instance_id": problem.instance_id,
                "num_qubits": problem.num_qubits,
                "runner": args.runner,
                "optimal_cost": exact["cost"] if exact else None,
                "gap_pct": gap,
            },
        )
        print(f"Saved   : {args.save}")
    if args.draw and solution is not None:
        problem.draw_solution(
            solution,
            filepath=args.draw,
            optimal_solution=exact.get("solution") if exact else None,
        )
