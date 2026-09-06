"""
scripts/merge_tsp.py

Merges all parquet shards of a given SLURM array job into one file
and compute stats.

Usage:
    python scripts/merge_tsp.py --size 16 --run-id 123456
"""

import argparse
import os

from quantum_or_lib.benchmarking import merge_shards
from quantum_or_lib.stats import BenchmarkStats


def parse_args():
    parser = argparse.ArgumentParser(description="Merge TSP benchmark shards")
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument(
        "--run-id",
        default=os.environ.get("SLURM_ARRAY_JOB_ID"),
        help="run_id used for the shards (defaults to $SLURM_ARRAY_JOB_ID).",
    )
    parser.add_argument("--output-dir", default="./experiments/")
    parser.add_argument("--delete-shards", action="store_true")
    parser.add_argument("--experiment-name", default="expe")
    parser.add_argument(
        "--stats-threshold",
        type=float,
        default=0.90,
        help="Threshold passed to BenchmarkStats.compute_all (default: 0.90).",
    )
    parser.add_argument(
        "--skip-stats",
        action="store_true",
        help="Skip stats computation, only merge shards.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.run_id:
        raise ValueError("--run-id is required (or set $SLURM_ARRAY_JOB_ID).")

    experiment_name = f"{args.experiment_name}_n{args.size}"

    df = merge_shards(
        output_dir=args.output_dir,
        experiment_name=experiment_name,
        run_id=args.run_id,
        delete_shards=args.delete_shards,
    )

    if args.skip_stats:
        return

    print("\n[Computing unified stats...]")
    stats = BenchmarkStats(df)
    stats.compute_all(threshold=args.stats_threshold)
    stats.summary()

    stats_path = os.path.join(
        args.output_dir, f"{args.run_id}-{experiment_name}-stats.csv"
    )
    stats.to_csv(stats_path, aggregated=True)
    print(f"  Stats CSV : {stats_path}")


if __name__ == "__main__":
    main()
