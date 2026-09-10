"""
scripts/bench_fvqe_encoding.py

Benchmark FVQE on TSP across multiple encodings and random instances.
Produces raw run records (Parquet by default) — computing derived stats
(gaps, success rates, etc.) from the output is left to the caller.

Usage:
    python scripts/bench_fvqe_encoding.py --size 4 --instances 10 --runs 5 --iters 50
    python scripts/bench_fvqe_encoding.py --size 4 --instances 5 --runs 3 --iters 30 --output verbose

    # Benchmark only specific encodings
    python scripts/bench_fvqe_encoding.py --size 4 --instances 5 --runs 3 --iters 30 --encodings lehmer gray_trotter
"""

import argparse
import os
from datetime import datetime

from quantum_or_lib.algorithms import FVQE
from quantum_or_lib.benchmarking import Benchmark, MetricsConfig, sharding, sweep
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.runners import AerRunner

from quantum_or_problems.problems.travelling_salesman.encodings import (
    GrayTrotterEncoding,
    GroupEncoding,
    LehmerEncoding,
    MillerEncoding,
    OneHotEncoding,
)
from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="TSP FVQE Benchmark")
    parser.add_argument(
        "--size", type=int, default=4, help="Number of cities (default: 4)."
    )
    parser.add_argument(
        "--num-instances",
        type=int,
        default=20,
        help="Number of random instances per encoding (default: 10).",
    )
    parser.add_argument(
        "--runs", type=int, default=1, help="Runs per instance (default: 1)."
    )
    parser.add_argument(
        "--iters", type=int, default=10, help="FVQE iterations per run (default: 50)."
    )
    parser.add_argument(
        "--shots", type=int, default=100, help="Measurement shots (default: 1000)."
    )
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
        "--output-dir",
        default="./experiments/",
        help="Output directory (default: ./experiments/).",
    )
    return parser.parse_args()


# Main ----------------------------------------------------------------------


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
    # runner = NumpyFastRunner()

    # p_qaoa = 1
    p_fvqe = 1

    shard_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    n_shards = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))

    slurm_id = os.environ.get("SLURM_ARRAY_JOB_ID") or None
    ts = datetime.now().strftime("%Y_%m_%d_%Hh%M")
    run_tag = f"{slurm_id}-{ts}" if slurm_id else f"{ts}"
    experiments_name = f"tsp_n{args.size}"

    print("\n[TSP Benchmark]")
    print(f"Cities    : {args.size}")
    print(f"Iters/run : {args.iters}")
    print(f"Shots/run : {args.shots}")

    from quantum_or_problems.ansatz.ansatz_test import (
        one_layer_brickwork_ansatz,
        two_layer_brickwork_ansatz,
    )

    algorithms = sweep(
        cls=FVQE,
        axes={
            "encoding": {
                "lehmer": LehmerEncoding(),
                #    "gray_trotter": GrayTrotterEncoding(),
                #    "group": GroupEncoding(args.size),
                "miller": MillerEncoding(),
            },
            "ansatz": {
                "noCX": None,
                #    "1CX": one_layer_brickwork_ansatz,
                #    "2CX": two_layer_brickwork_ansatz,
            },
        },
        problem_wrapper_factory=lambda encoding: (
            lambda p: TSPProblem(distance_matrix=p.distance_matrix, encoding=encoding)
        ),
        base_run_kwargs={
            "p": p_fvqe,
            "max_eval": args.iters,
            "num_shots": args.shots,
        },
        name_template="FVQE-{encoding}-{ansatz}",
    )

    benchmark = Benchmark(
        problem_factory=lambda seed: TSPProblem.generate_instance(
            n_cities=args.size,
            seed=seed,
            encoding=OneHotEncoding(),
        ),
        algorithms=algorithms,
        runner=runner,
        instance_params=[{"seed": i} for i in range(args.num_instances)],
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

    # Sharding is external to Benchmark: build the full work plan, then
    # split it (by whole instance, so ILP ground truth is never recomputed
    # across shards) before handing the slice to run(). With n_shards=1
    # (no SLURM array), by_instance(shard_id=0, n_shards=1) just returns
    # everything, so this path also covers the plain single-process case.
    all_items = benchmark.all_work_items()
    work_items = sharding.by_instance(all_items, shard_id=shard_id, n_shards=n_shards)

    benchmark.run(work_items=work_items, shard_id=shard_id, n_shards=n_shards)


if __name__ == "__main__":
    main()
