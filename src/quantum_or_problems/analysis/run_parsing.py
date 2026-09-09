"""Parsing utilities for raw FVQE run Parquet files into clean Polars frames."""

from __future__ import annotations

import polars as pl
from quantum_or_lib.stats.stats import load_parquet


def parse_run_parquet(path: str) -> pl.DataFrame:
    """
    Loads a raw runs Parquet (1 row = 1 run), unpacks histories, and
    derives encoding/n_cities/instance_seed.

    best_cost_history stays raw (per-iteration minimum, not a running
    minimum) — consumers needing a monotone convergence curve apply
    cum_min themselves (see quantum_or_lib.stats.stats.compute_all, or
    convergence_at_iteration.add_cost_at_iteration_columns for this module).
    """
    df = load_parquet(path)

    df = df.with_columns(
        pl.col("algorithm").str.split("-").list.get(1).alias("encoding"),
        pl.col("instance_id")
        .str.extract(r"_n(\d+)_", 1)
        .cast(pl.Int64)
        .alias("n_cities"),
        pl.col("instance_id")
        .str.extract(r"_seed(\d+)$", 1)
        .cast(pl.Int64)
        .alias("instance_seed"),
    )

    return df


def convergence_metrics(
    df: pl.DataFrame, threshold_ratio: float = 1.05
) -> pl.DataFrame:
    """
    Adds per-run convergence metrics derived from the histories.

    Uses the running minimum of best_cost_history internally (raw values
    are turned into a monotone curve via cum_min before computing
    iter_to_threshold).
    """
    df = df.with_columns(
        pl.col("best_cost_history")
        .list.eval(pl.element().cum_min())
        .alias("_running_min"),
        pl.col("best_cost_history").list.len().alias("n_iterations"),
        pl.col("energy_history")
        .list.eval(pl.element().diff().abs())
        .alias("_energy_abs_diffs"),
        (pl.col("best_cost") / pl.col("optimal_cost")).alias("approx_ratio"),
    )

    df = df.with_columns(
        pl.struct(["_running_min", "optimal_cost"])
        .map_elements(
            lambda s: next(
                (
                    i
                    for i, c in enumerate(s["_running_min"])
                    if c <= threshold_ratio * s["optimal_cost"]
                ),
                None,
            ),
            return_dtype=pl.Int64,
        )
        .alias("iter_to_threshold"),
        pl.col("_energy_abs_diffs").list.head(20).list.mean().alias("early_roughness"),
        pl.col("_energy_abs_diffs").list.mean().alias("mean_roughness"),
    )

    return df.drop("_energy_abs_diffs", "_running_min")


def aggregate_by_config(df: pl.DataFrame) -> pl.DataFrame:
    """One row per (encoding, n_cities, instance_id) — aggregates across the n_runs."""
    return (
        df.group_by(["encoding", "n_cities", "instance_id", "instance_seed"])
        .agg(
            pl.len().alias("n_runs"),
            pl.col("best_cost").mean().alias("mean_best_cost"),
            pl.col("best_cost").std().alias("std_best_cost"),
            pl.col("approx_ratio").mean().alias("mean_approx_ratio"),
            pl.col("approx_ratio").std().alias("std_approx_ratio"),
            pl.col("iter_to_threshold").mean().alias("mean_iter_to_threshold"),
            pl.col("iter_to_threshold")
            .is_not_null()
            .sum()
            .alias("n_reached_threshold"),
            pl.col("early_roughness").mean().alias("mean_early_roughness"),
            pl.col("early_roughness").std().alias("std_early_roughness"),
            pl.col("mean_roughness").mean().alias("mean_mean_roughness"),
            pl.col("n_circuit_executions").mean().alias("mean_circuit_executions"),
        )
        .sort(["encoding", "n_cities", "instance_id"])
    )
