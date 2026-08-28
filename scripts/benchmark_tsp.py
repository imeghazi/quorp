"""
scripts/benchmark_tsp.py

Benchmark FVQE on TSP across multiple encodings and random instances.
Produces per-encoding Parquet files and a unified stats CSV.

Usage:
    python scripts/benchmark_tsp.py --size 4 --instances 10 --runs 5 --iters 50
    python scripts/benchmark_tsp.py --size 4 --instances 5 --runs 3 --iters 30 --output verbose

    # Benchmark only specific encodings
    python scripts/benchmark_tsp.py --size 4 --instances 5 --runs 3 --iters 30 --encodings lehmer gray_trotter
"""

import argparse
import os
from datetime import datetime

from quantum_or_lib.algorithms import FVQE
from quantum_or_lib.benchmarking import AlgorithmConfig, Benchmark, MetricsConfig
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.runners import AerRunner
from quantum_or_lib.stats import BenchmarkStats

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
        "--instances",
        type=int,
        default=10,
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

    ts = datetime.now().strftime("%Y-%m-%d_%Hh%M")
    experiments_name = f"tsp_n{args.size}"

    print("\n[TSP Benchmark]")
    print(f"Cities    : {args.size}")
    print(f"Iters/run : {args.iters}")
    print(f"Shots/run : {args.shots}")

    from quantum_or_problems.ansatz.ansatz_test import (
        one_layer_brickwork_ansatz,
        two_layer_brickwork_ansatz,
    )

    benchmark = Benchmark(
        problem_factory=lambda seed: TSPProblem.generate_instance(
            n_cities=args.size,
            seed=seed,
            encoding=OneHotEncoding(),
        ),
        algorithms=[
            AlgorithmConfig(
                cls=FVQE,
                name="FVQE-lehmer-noCX",
                problem_wrapper=lambda p: TSPProblem(
                    distance_matrix=p.distance_matrix,
                    encoding=LehmerEncoding(),
                ),
                run_kwargs={
                    "p": p_fvqe,
                    "max_eval": args.iters,
                    "num_shots": args.shots,
                },
            ),
            AlgorithmConfig(
                cls=FVQE,
                name="FVQE-gray_trotter-noCX",
                problem_wrapper=lambda p: TSPProblem(
                    distance_matrix=p.distance_matrix,
                    encoding=GrayTrotterEncoding(),
                ),
                run_kwargs={
                    "p": p_fvqe,
                    "max_eval": args.iters,
                    "num_shots": args.shots,
                },
            ),
            AlgorithmConfig(
                cls=FVQE,
                name="FVQE-group-noCX",
                problem_wrapper=lambda p: TSPProblem(
                    distance_matrix=p.distance_matrix,
                    encoding=GroupEncoding(args.size),
                ),
                run_kwargs={
                    "p": p_fvqe,
                    "max_eval": args.iters,
                    "num_shots": args.shots,
                },
            ),
            AlgorithmConfig(
                cls=FVQE,
                name="FVQE-miller-noCX",
                problem_wrapper=lambda p: TSPProblem(
                    distance_matrix=p.distance_matrix,
                    encoding=MillerEncoding(),
                ),
                run_kwargs={
                    "p": p_fvqe,
                    "max_eval": args.iters,
                    "num_shots": args.shots,
                },
            ),
            AlgorithmConfig(
                cls=FVQE,
                name="FVQE-lehmer-no1CX",
                problem_wrapper=lambda p: TSPProblem(
                    distance_matrix=p.distance_matrix,
                    encoding=LehmerEncoding(),
                ),
                run_kwargs={
                    "p": p_fvqe,
                    "max_eval": args.iters,
                    "num_shots": args.shots,
                    "ansatz": one_layer_brickwork_ansatz,
                },
            ),
            AlgorithmConfig(
                cls=FVQE,
                name="FVQE-gray_trotter-no1CX",
                problem_wrapper=lambda p: TSPProblem(
                    distance_matrix=p.distance_matrix,
                    encoding=GrayTrotterEncoding(),
                ),
                run_kwargs={
                    "p": p_fvqe,
                    "max_eval": args.iters,
                    "num_shots": args.shots,
                    "ansatz": one_layer_brickwork_ansatz,
                },
            ),
            AlgorithmConfig(
                cls=FVQE,
                name="FVQE-group-no1CX",
                problem_wrapper=lambda p: TSPProblem(
                    distance_matrix=p.distance_matrix,
                    encoding=GroupEncoding(args.size),
                ),
                run_kwargs={
                    "p": p_fvqe,
                    "max_eval": args.iters,
                    "num_shots": args.shots,
                    "ansatz": one_layer_brickwork_ansatz,
                },
            ),
            AlgorithmConfig(
                cls=FVQE,
                name="FVQE-miller-no1CX",
                problem_wrapper=lambda p: TSPProblem(
                    distance_matrix=p.distance_matrix,
                    encoding=MillerEncoding(),
                ),
                run_kwargs={
                    "p": p_fvqe,
                    "max_eval": args.iters,
                    "num_shots": args.shots,
                    "ansatz": one_layer_brickwork_ansatz,
                },
            ),
            AlgorithmConfig(
                cls=FVQE,
                name="FVQE-lehmer-no2CX",
                problem_wrapper=lambda p: TSPProblem(
                    distance_matrix=p.distance_matrix,
                    encoding=LehmerEncoding(),
                ),
                run_kwargs={
                    "p": p_fvqe,
                    "max_eval": args.iters,
                    "num_shots": args.shots,
                    "ansatz": two_layer_brickwork_ansatz,
                },
            ),
            AlgorithmConfig(
                cls=FVQE,
                name="FVQE-gray_trotter-no2CX",
                problem_wrapper=lambda p: TSPProblem(
                    distance_matrix=p.distance_matrix,
                    encoding=GrayTrotterEncoding(),
                ),
                run_kwargs={
                    "p": p_fvqe,
                    "max_eval": args.iters,
                    "num_shots": args.shots,
                    "ansatz": two_layer_brickwork_ansatz,
                },
            ),
            AlgorithmConfig(
                cls=FVQE,
                name="FVQE-group-no2CX",
                problem_wrapper=lambda p: TSPProblem(
                    distance_matrix=p.distance_matrix,
                    encoding=GroupEncoding(args.size),
                ),
                run_kwargs={
                    "p": p_fvqe,
                    "max_eval": args.iters,
                    "num_shots": args.shots,
                    "ansatz": two_layer_brickwork_ansatz,
                },
            ),
            AlgorithmConfig(
                cls=FVQE,
                name="FVQE-miller-no2CX",
                problem_wrapper=lambda p: TSPProblem(
                    distance_matrix=p.distance_matrix,
                    encoding=MillerEncoding(),
                ),
                run_kwargs={
                    "p": p_fvqe,
                    "max_eval": args.iters,
                    "num_shots": args.shots,
                    "ansatz": two_layer_brickwork_ansatz,
                },
            ),
        ],
        runner=runner,
        instance_params=[{"seed": i} for i in range(args.instances)],
        n_runs_per_instance=args.runs,
        include_ilp=True,
        metrics=MetricsConfig(
            energy_history=True,
            best_cost_history=True,
            n_circuit_executions=True,
            optimal_cost=True,
            counts=True,
            optimal_params=True,
        ),
        output_dir=args.output_dir,
        output_level=level,
        experiment_name=experiments_name,
    )
    df = benchmark.run()

    print("\n[Computing unified stats...]")

    stats = BenchmarkStats(df)
    stats.compute_all(threshold=0.90)
    stats.summary()

    # Export
    stats_path = os.path.join(args.output_dir, f"{experiments_name}_stats_{ts}.csv")
    stats.to_csv(stats_path, aggregated=True)


if __name__ == "__main__":
    main()
