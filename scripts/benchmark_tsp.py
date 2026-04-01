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

from quantum_or_lib.algorithms import FVQE
from quantum_or_lib.runners import AerRunner
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.benchmarking import Benchmark, AlgorithmConfig, MetricsConfig
from quantum_or_lib.stats import BenchmarkStats

from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem
from quantum_or_problems.problems.travelling_salesman.encodings import (
    OneHotEncoding,
    LehmerEncoding,
    GrayTrotterEncoding,
    LorenzoEncoding,
)


ALL_ENCODINGS = {
    "one_hot": OneHotEncoding(),
    "lehmer": LehmerEncoding(),
    "gray_trotter": GrayTrotterEncoding(),
    "lorenzo": LorenzoEncoding(),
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
        "--iters", type=int, default=50, help="FVQE iterations per run (default: 50)."
    )
    parser.add_argument(
        "--shots", type=int, default=1000, help="Measurement shots (default: 1000)."
    )
    parser.add_argument(
        "--encodings",
        nargs="+",
        default=list(ALL_ENCODINGS.keys()),
        choices=list(ALL_ENCODINGS.keys()),
        help="Encodings to benchmark (default: all).",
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = parse_args()
    level = OutputLevel(args.output)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs("./img", exist_ok=True)

    runner = AerRunner(method="matrix_product_state")
    backend = "qiskit"

    print("\n[TSP Benchmark]")
    print(f"Cities    : {args.size}")
    print(f"Encodings : {args.encodings}")
    print(f"Instances : {args.instances}")
    print(f"Runs/inst : {args.runs}")
    print(f"Iters/run : {args.iters}")
    print(f"Shots/run : {args.shots}")

    benchmark = Benchmark(
        # Global factory produces raw data — the graph
        problem_factory=lambda seed: TSPProblem.generate_instance(
            n_cities=4,
            seed=seed,
            encoding=OneHotEncoding(),  # default, overridden per algo
            backend=backend,
        ),
        algorithms=[
            AlgorithmConfig(
                cls=FVQE,
                name="FVQE-lehmer",
                problem_wrapper=lambda p: TSPProblem(
                    distance_matrix=p.distance_matrix,
                    encoding=LehmerEncoding(),
                    backend=backend,
                ),
                init_kwargs=dict(ansatz=LehmerEncoding().ansatz),
                run_kwargs=dict(
                    p=1,
                    num_iterations=args.iters,
                    num_shots=args.shots,
                ),
            ),
            AlgorithmConfig(
                cls=FVQE,
                name="FVQE-lorenzo",
                problem_wrapper=lambda p: TSPProblem(
                    distance_matrix=p.distance_matrix,
                    encoding=LorenzoEncoding(),
                    backend=backend,
                ),
                init_kwargs=dict(ansatz=LorenzoEncoding().ansatz),
                run_kwargs=dict(
                    p=1,
                    num_iterations=args.iters,
                    num_shots=args.shots,
                ),
            ),
        ],
        runner=runner,
        instance_params=[{"seed": i} for i in range(args.instances)],
        n_runs_per_instance=args.runs,
        include_ilp=False,  # TSP uses solve_exactly, not ILP
        metrics=MetricsConfig(
            energy_history=True,
            best_cost_history=True,
            n_circuit_executions=True,
            optimal_cost=True,  # stored from solve_exactly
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

    # Per-encoding summary
    for enc_name in args.encodings:
        print(f"\n  [{enc_name}]")
        stats.filter(algorithm=f"FVQE-{enc_name}").summary()

    # Export
    stats_path = os.path.join(args.output_dir, f"tsp_n{args.size}_stats.csv")
    stats.to_csv(stats_path, aggregated=True)
    print(f"\nStats saved to {stats_path}")


if __name__ == "__main__":
    main()
