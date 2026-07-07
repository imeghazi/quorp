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

import os
import argparse
from scipy.optimize import minimize


from quantum_or_lib.algorithms import FVQE, QAOA
from quantum_or_lib.runners import NumpyFastRunner, AerRunner
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.benchmarking import Benchmark, AlgorithmConfig, MetricsConfig
from quantum_or_lib.stats import BenchmarkStats

from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem
from quantum_or_problems.problems.travelling_salesman.encodings import (
    OneHotEncoding,
    LehmerEncoding,
    GrayTrotterEncoding,
    GroupEncoding,
)


ALL_ENCODINGS = {
    "lehmer": LehmerEncoding,
    "gray_trotter": GrayTrotterEncoding,
    "group": GroupEncoding,
}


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
        "--runs", type=int, default=3, help="Runs per instance (default: 3)."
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

    print("\n[TSP Benchmark]")
    print(f"Cities    : {args.size}")
    print(f"Iters/run : {args.iters}")
    print(f"Shots/run : {args.shots}")

    benchmark = Benchmark(
        problem_factory=lambda seed: TSPProblem.generate_instance(
            n_cities=args.size,
            seed=seed,
            encoding=OneHotEncoding(),
        ),
        algorithms=[
            # AlgorithmConfig(
            #     cls=QAOA,
            #     name="QAOA",
            #     problem_wrapper=lambda p: TSPProblem(
            #         distance_matrix=p.distance_matrix, encoding=OneHotEncoding()
            #     ),
            #     init_kwargs=dict(
            #         optimizer=lambda f, x0, maxiter=None: minimize(
            #             f,
            #             x0,
            #             method="COBYLA",
            #             options={"maxiter": maxiter} if maxiter else {},
            #         )
            #     ),
            #     run_kwargs=dict(
            #         p=p_qaoa,
            #         num_shots=args.shots,
            #         num_iterations=args.iters,
            #     ),
            # ),
            AlgorithmConfig(
                cls=FVQE,
                name="FVQE-lehmer",
                problem_wrapper=lambda p: TSPProblem(
                    distance_matrix=p.distance_matrix,
                    encoding=LehmerEncoding(),
                ),
                run_kwargs=dict(
                    p=p_fvqe,
                    num_iterations=args.iters,
                    num_shots=args.shots,
                ),
            ),
            AlgorithmConfig(
                cls=FVQE,
                name="FVQE-gray_trotter",
                problem_wrapper=lambda p: TSPProblem(
                    distance_matrix=p.distance_matrix,
                    encoding=GrayTrotterEncoding(),
                ),
                run_kwargs=dict(
                    p=p_fvqe,
                    num_iterations=args.iters,
                    num_shots=args.shots,
                ),
            ),
            AlgorithmConfig(
                cls=FVQE,
                name="FVQE-group",
                problem_wrapper=lambda p: TSPProblem(
                    distance_matrix=p.distance_matrix,
                    encoding=GroupEncoding(),
                ),
                run_kwargs=dict(
                    p=p_fvqe,
                    num_iterations=args.iters,
                    num_shots=args.shots,
                ),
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
        experiment_name=f"tsp_n{args.size}",
    )
    df = benchmark.run()

    print("\n[Computing unified stats...]")

    stats = BenchmarkStats(df)
    stats.compute_all(threshold=0.95)
    stats.summary()

    # Export
    stats_path = os.path.join(args.output_dir, f"tsp_n{args.size}_stats.csv")
    stats.to_csv(stats_path, aggregated=True)


if __name__ == "__main__":
    main()
