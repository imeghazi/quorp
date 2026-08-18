"""Parsing utilities for raw FVQE run CSVs into clean Polars frames."""

from __future__ import annotations

import polars as pl


def parse_run_csv(path: str) -> pl.DataFrame:
    """Loads a raw runs CSV (1 row = 1 run) and derives encoding/n_cities."""
    df = pl.read_csv(
        path,
        infer_schema_length=10000,
        schema_overrides={"best_bitstring": pl.String},
    )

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

    for col in ["energy_history", "best_cost_history"]:
        if col in df.columns:
            df = df.with_columns(
                pl.col(col)
                .str.split(", ")
                .list.eval(pl.element().cast(pl.Float64))
                .alias(col)
            )

    return df


def convergence_metrics(
    df: pl.DataFrame, threshold_ratio: float = 1.05
) -> pl.DataFrame:
    """Adds per-run convergence metrics derived from the histories."""
    df = df.with_columns(
        pl.col("best_cost_history").list.len().alias("n_iterations"),
        pl.col("energy_history")
        .list.eval(pl.element().diff().abs())
        .alias("_energy_abs_diffs"),
        (pl.col("best_cost") / pl.col("optimal_cost")).alias("approx_ratio"),
    )

    df = df.with_columns(
        pl.struct(["best_cost_history", "optimal_cost"])
        .map_elements(
            lambda s: next(
                (
                    i
                    for i, c in enumerate(s["best_cost_history"])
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

    return df.drop("_energy_abs_diffs")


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
