"""
scripts/benchmark_iterative_fvqe.py

Benchmark IterativeFVQE (truncated group encoding + 2-opt rounds) against
classic FVQE with Lehmer encoding.

Usage:
    python scripts/benchmark_iterative_fvqe.py --size 8 --instances 10 --runs 5 --iters 50 --rounds 5
"""

import argparse
import os
from datetime import datetime

from quantum_or_lib.algorithms import FVQE
from quantum_or_lib.benchmarking import Benchmark, MetricsConfig, sharding, sweep
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.runners import AerRunner

from quantum_or_problems.problems.travelling_salesman.algorithms.iterative_fvqe import (
    IterativeFVQE,
)
from quantum_or_problems.problems.travelling_salesman.encodings import (
    LehmerEncoding,
    MillerEncoding,
    TruncatedGroupEncoding,
)
from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="IterativeFVQE Benchmark")
    parser.add_argument("--size", type=int, default=8, help="Number of cities.")
    parser.add_argument(
        "--instances", type=int, default=10, help="Random instances (default: 10)."
    )
    parser.add_argument(
        "--runs", type=int, default=1, help="Runs per instance (default: 1)."
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=50,
        help="FVQE iterations per round/run (default: 50).",
    )
    parser.add_argument(
        "--shots", type=int, default=100, help="Measurement shots (default: 100)."
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=5,
        help="FVQE/2-opt rounds (IterativeFVQE only) (default: 5).",
    )
    parser.add_argument("--tol", type=float, default=None, help="Plateau tolerance.")
    parser.add_argument("--patience", type=int, default=10, help="Plateau window.")
    parser.add_argument(
        "--max-threads", type=int, default=0, help="Maximum number of threads."
    )
    parser.add_argument(
        "--max-memory", type=int, default=0, help="Maximum size of memory usage."
    )
    parser.add_argument(
        "--output", default="compact", choices=["compact", "verbose", "debug"]
    )
    parser.add_argument(
        "--output-dir", default="./experiments/", help="Output directory."
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = parse_args()
    level = OutputLevel(args.output)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs("./img", exist_ok=True)

    runner = AerRunner(
        method="matrix_product_state",
        max_parallel_threads=args.max_threads,
        max_memory_mb=args.max_memory,
    )

    p_fvqe = 1

    shard_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    n_shards = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
    slurm_id = os.environ.get("SLURM_ARRAY_JOB_ID") or None
    ts = datetime.now().strftime("%Y_%m_%d_%Hh%M")
    run_tag = f"{slurm_id}" if slurm_id else f"{ts}"
    experiments_name = f"tsp_iterative_n{args.size}"

    print("\n[IterativeFVQE Benchmark]")
    print(f"Cities    : {args.size}")
    print(f"Iters/run : {args.iters}")
    print(f"Rounds    : {args.rounds}")
    print(f"Shots/run : {args.shots}")

    # Classic FVQE — Lehmer encoding baseline
    lehmer_algorithms = sweep(
        cls=FVQE,
        axes={"encoding": {"lehmer": LehmerEncoding()}},
        problem_wrapper_factory=lambda encoding: (
            lambda p: TSPProblem(distance_matrix=p.distance_matrix, encoding=encoding)
        ),
        base_run_kwargs={
            "p": p_fvqe,
            "max_eval": args.iters,
            "num_shots": args.shots,
            "tol": args.tol,
            "patience": args.patience,
        },
        name_template="FVQE-{encoding}",
    )

    # IterativeFVQE — truncated group encoding + 2-opt rounds
    iterative_algorithms = sweep(
        cls=IterativeFVQE,
        axes={
            "encoding": {
                # "truncated_group": TruncatedGroupEncoding(args.size),
                "miller": MillerEncoding(),
                # "lehmer": LehmerEncoding(),
            }
        },
        problem_wrapper_factory=lambda encoding: (
            lambda p: TSPProblem(distance_matrix=p.distance_matrix, encoding=encoding)
        ),
        base_run_kwargs={
            "n_rounds": args.rounds,
            "p": p_fvqe,
            "max_eval": args.iters,
            "num_shots": args.shots,
            "tol": args.tol,
            "patience": args.patience,
        },
        name_template="IterativeFVQE-{encoding}",
    )

    algorithms = lehmer_algorithms + iterative_algorithms

    benchmark = Benchmark(
        problem_factory=lambda seed: TSPProblem.generate_instance(
            n_cities=args.size,
            seed=seed,
            encoding=LehmerEncoding(),
        ),
        algorithms=algorithms,
        runner=runner,
        instance_params=[{"seed": i} for i in range(args.instances)],
        n_runs_per_instance=args.runs,
        include_ilp=True,
        metrics=MetricsConfig(
            num_circuit_executions=True,
            optimal_cost=True,
            final_params=True,
            final_counts=True,
            energy_history=True,
            best_cost_history=True,
            counts_history=False,
        ),
        output_dir=args.output_dir,
        output_level=level,
        experiment_name=experiments_name,
        run_tag=run_tag,
    )

    all_items = benchmark.all_work_items()
    work_items = sharding.by_instance(all_items, shard_id=shard_id, n_shards=n_shards)

    benchmark.run(work_items=work_items, shard_id=shard_id, n_shards=n_shards)


if __name__ == "__main__":
    main()
