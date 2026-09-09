"""
scripts/merge_tsp.py

Two independent, notebook-callable steps for TSP benchmark shards:
    1. merge_experiment() — merges all Parquet shards of a SLURM array job.
    2. compute_stats()    — computes and exports unified stats from merged runs.

Problem size is read from the merged data itself (problem_size column),
not passed in — one run_id/experiment_name can therefore cover any size.

Usage (notebook):

    from scripts.merge_tsp import merge_experiment, compute_stats

    runs = merge_experiment(run_id="123456", experiment_name="expe")
    stats = compute_stats(runs, run_id="123456", experiment_name="expe")
"""

import os

import polars as pl
from quantum_or_lib.benchmarking import merge_shards
from quantum_or_lib.stats import stats as qstats


def merge_experiment(
    run_id: str,
    experiment_name: str = "expe",
    output_dir: str = "./experiments/",
    delete_shards: bool = False,
) -> pl.DataFrame:
    """
    Merges all Parquet shards for a given run_id/experiment_name into one
    run-level DataFrame, with histories unpacked.

    Args:
        run_id:          run_id shared by all shards (e.g. SLURM_ARRAY_JOB_ID).
        experiment_name: experiment name prefix used by the shards.
        output_dir:      directory containing the shard files.
        delete_shards:   if True, deletes individual shard files after merging.

    Returns:
        Merged run-level DataFrame (histories unpacked into flat columns).
    """
    df = merge_shards(
        output_dir=output_dir,
        experiment_name=experiment_name,
        run_id=run_id,
        delete_shards=delete_shards,
    )
    return qstats.unpack_histories(df)


def compute_stats(
    runs: pl.DataFrame,
    run_id: str,
    experiment_name: str = "expe",
    output_dir: str = "./experiments/",
    threshold: float = 0.90,
) -> pl.DataFrame:
    """
    Computes unified stats from merged runs and exports them to CSV.

    Problem size is read from the `problem_size` column of `runs` for the
    output filename, rather than being passed in.

    Args:
        runs:            merged run-level DataFrame (output of merge_experiment).
        run_id:          run_id, used for the output filename.
        experiment_name: experiment name, used for the output filename.
        output_dir:      directory to write the stats CSV to.
        threshold:       fraction of optimal defining the threshold (0-1).

    Returns:
        Aggregated stats DataFrame.
    """
    runs_with_metrics = qstats.compute_all(runs, threshold=threshold)
    agg = qstats.aggregate(runs_with_metrics)
    qstats.print_summary(agg)

    stats_path = os.path.join(output_dir, f"{run_id}-{experiment_name}-stats.csv")
    qstats.write_csv(agg, stats_path)
    print(f"  Stats CSV : {stats_path}")

    return agg
