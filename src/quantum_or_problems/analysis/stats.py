"""
quantum_or_lib/stats/stats.py
"""

import json

import numpy as np
import polars as pl


def add_convergence_metrics(
    df: pl.DataFrame, threshold_ratio: float = 1.05
) -> pl.DataFrame:
    """
    Adds per-run convergence metrics derived from best_cost_history and
    energy_history.

    Added columns:
        approx_ratio:       best_cost / optimal_cost.
        n_iterations:        length of best_cost_history.
        iter_to_threshold:    first iteration where the running minimum of
                             best_cost_history <= threshold_ratio * optimal_cost,
                             or null if never reached.
        early_roughness:      mean |Δenergy| over the first 20 iterations.
        mean_roughness:        mean |Δenergy| over the whole run.

    Args:
        df:              DataFrame from load_runs(), with best_cost_history,
                        energy_history, best_cost, optimal_cost columns.
        threshold_ratio: e.g. 1.05 means "within 5% of optimal".

    Returns:
        DataFrame with the metrics above added.
    """
    df = df.with_columns(
        (pl.col("best_cost") / pl.col("optimal_cost")).alias("approx_ratio"),
        pl.col("best_cost_history").list.len().alias("n_iterations"),
        pl.col("best_cost_history")
        .list.eval(pl.element().cum_min())
        .alias("_running_min"),
        pl.col("energy_history")
        .list.eval(pl.element().diff().abs())
        .alias("_energy_abs_diffs"),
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

    return df.drop("_running_min", "_energy_abs_diffs")


def compute_approx_ratio(df: pl.DataFrame) -> pl.DataFrame:
    """Computes approx_ratio = best_cost / optimal_cost."""
    if "optimal_cost" not in df.columns:
        return df
    return df.with_columns(
        (pl.col("best_cost") / pl.col("optimal_cost")).alias("approx_ratio")
    )


def compute_reached_optimal(df: pl.DataFrame, tol: float = 1e-6) -> pl.DataFrame:
    """Computes reached_optimal = best_cost <= optimal_cost + tol."""
    if "optimal_cost" not in df.columns:
        return df
    return df.with_columns(
        (pl.col("best_cost") <= pl.col("optimal_cost") + tol).alias("reached_optimal")
    )


def compute_random_adj_ratio(df: pl.DataFrame, random_cost: float) -> pl.DataFrame:
    """
    Computes random-adjusted approximation ratio:
        ratio = (random_cost - best_cost) / (random_cost - optimal_cost)
        0 = no better than random, 1 = optimal.
    """
    if "optimal_cost" not in df.columns:
        return df
    denom = random_cost - pl.col("optimal_cost")
    return df.with_columns(
        pl.when(denom.abs() > 1e-10)
        .then((random_cost - pl.col("best_cost")) / denom)
        .otherwise(1.0)
        .alias("random_adj_ratio")
    )


def compute_time_to_threshold(
    df: pl.DataFrame, threshold: float = 0.95
) -> pl.DataFrame:
    """
    Computes time_to_threshold: the fraction of time_to_solution elapsed
    when the running-minimum of best_cost_history first crosses the
    threshold. threshold=0.95 means best_cost <= 1.05 * optimal_cost.

    best_cost_history is stored raw (per-iteration minimum, not yet a
    running minimum) — this function applies cum_min internally before
    computing the crossing point.
    """
    if "best_cost_history" not in df.columns or "optimal_cost" not in df.columns:
        return df

    def _find_threshold_step(row) -> float | None:
        history = row["best_cost_history"]
        optimal = row["optimal_cost"]
        total_time = row["time_to_solution"]
        if history is None or optimal is None or len(history) == 0:
            return None
        running_min = np.minimum.accumulate(history)
        target = optimal * (2 - threshold)
        n = len(running_min)
        for i, cost in enumerate(running_min):
            if cost <= target:
                return total_time * (i + 1) / n
        return None

    return df.with_columns(
        pl.struct(["best_cost_history", "optimal_cost", "time_to_solution"])
        .map_elements(_find_threshold_step, return_dtype=pl.Float64)
        .alias("time_to_threshold")
    )


def compute_threshold_reached(
    df: pl.DataFrame, threshold: float = 0.95
) -> pl.DataFrame:
    """Computes threshold_reached = best_cost <= optimal_cost * (2 - threshold)."""
    if "optimal_cost" not in df.columns:
        return df
    return df.with_columns(
        (pl.col("best_cost") <= pl.col("optimal_cost") * (2 - threshold)).alias(
            "threshold_reached"
        )
    )


def compute_proportion_optimal(df: pl.DataFrame, cost_fn) -> pl.DataFrame:
    """
    Computes proportion_optimal: fraction of shots in `counts` that hit
    the optimal cost. Requires counts (JSON string) and optimal_cost.
    """
    if "counts" not in df.columns or "optimal_cost" not in df.columns:
        return df

    def _proportion(row) -> float | None:
        counts_str = row["counts"]
        optimal_cost = row["optimal_cost"]
        if counts_str is None or optimal_cost is None:
            return None
        counts = json.loads(counts_str)
        total = sum(counts.values())
        if total == 0:
            return None
        n_optimal = sum(
            v for k, v in counts.items() if abs(cost_fn(k) - optimal_cost) < 1e-6
        )
        return n_optimal / total

    return df.with_columns(
        pl.struct(["counts", "optimal_cost"])
        .map_elements(_proportion, return_dtype=pl.Float64)
        .alias("proportion_optimal")
    )


def compute_time_to_stabilize(
    df: pl.DataFrame,
    patience: int = 5,
    rel_tol: float = 1e-5,
) -> pl.DataFrame:
    """
    Computes when the search plateaus, using the running-minimum of
    best_cost_history (raw per-iteration values are turned into a
    monotone curve internally via cum_min before detecting the plateau).
    """
    if "best_cost_history" not in df.columns:
        return df

    def _find_stabilize_info(row) -> dict:
        history = row["best_cost_history"]
        total_time = row["time_to_solution"]
        if history is None or len(history) < 2:
            return {
                "n_iters_to_stabilize": None,
                "time_to_stabilize": None,
                "stabilized": None,
            }

        running_min = np.minimum.accumulate(history)
        n = len(running_min)
        last_improvement_idx = 0
        for i in range(1, n):
            prev, curr = running_min[i - 1], running_min[i]
            denom = abs(prev) if abs(prev) > 1e-12 else 1.0
            rel_improvement = (prev - curr) / denom
            if rel_improvement > rel_tol:
                last_improvement_idx = i

        trailing_flat_iters = (n - 1) - last_improvement_idx
        stabilized = trailing_flat_iters >= patience
        n_iters = last_improvement_idx + 1
        time_val = total_time * n_iters / n if total_time is not None else None
        return {
            "n_iters_to_stabilize": float(n_iters),
            "time_to_stabilize": time_val,
            "stabilized": stabilized,
        }

    return df.with_columns(
        pl.struct(["best_cost_history", "time_to_solution"])
        .map_elements(
            _find_stabilize_info,
            return_dtype=pl.Struct(
                {
                    "n_iters_to_stabilize": pl.Float64,
                    "time_to_stabilize": pl.Float64,
                    "stabilized": pl.Boolean,
                }
            ),
        )
        .alias("_stabilize_info")
    ).unnest("_stabilize_info")


def compute_all(
    df: pl.DataFrame,
    threshold: float = 0.95,
    cost_fn=None,
    random_cost: float | None = None,
    stabilize_patience: int = 5,
    stabilize_rel_tol: float = 1e-4,
) -> pl.DataFrame:
    """
    Computes all available derived metrics in one call.

    Args:
        df:                  raw run DataFrame, already passed through
                             unpack_histories (see load_parquet).
        threshold:           fraction of optimal defining the threshold (0-1).
                             e.g. 0.95 means within 5% of optimal.
        cost_fn:             callable(bitstring) -> float, needed for
                             proportion_optimal. If None, skipped.
        random_cost:         expected cost of a random solution, for
                             random-adjusted ratio. If None, skipped.
        stabilize_patience:  see compute_time_to_stabilize.
        stabilize_rel_tol:   see compute_time_to_stabilize.

    Returns:
        DataFrame with all derived metric columns added.
    """
    df = compute_approx_ratio(df)
    df = compute_reached_optimal(df)
    df = compute_time_to_threshold(df, threshold=threshold)
    df = compute_threshold_reached(df, threshold=threshold)
    df = compute_time_to_stabilize(
        df, patience=stabilize_patience, rel_tol=stabilize_rel_tol
    )
    if random_cost is not None:
        df = compute_random_adj_ratio(df, random_cost=random_cost)
    if cost_fn is not None:
        df = compute_proportion_optimal(df, cost_fn=cost_fn)
    return df


# ------------------------------------------------------------------
# Aggregation
# ------------------------------------------------------------------


def aggregate(df: pl.DataFrame) -> pl.DataFrame:
    """
    Computes aggregated statistics grouped by (config_id, algorithm,
    problem_name, problem_size, instance_id).

    Aggregations computed:
        - mean, std, min of best_cost
        - mean, std of time_to_solution
        - mean, std of approx_ratio / random_adj_ratio (if present)
        - success_rate = mean(reached_optimal), n_runs_reached_optimal = sum
        - threshold_rate = mean(threshold_reached), n_runs_reached_threshold = sum
        - stabilize_rate = mean(stabilized), n_runs_stabilized = sum
        - mean, std of time_to_threshold / time_to_stabilize / proportion_optimal
        - mean, std of n_circuit_executions
        - n_runs (count)

    Args:
        df: run-level DataFrame, with derived metrics already computed
            (see compute_all).

    Returns:
        Aggregated DataFrame, one row per (config_id, instance_id).
    """
    group_keys = [
        "config_id",
        "algorithm",
        "problem_name",
        "problem_size",
        "instance_id",
    ]
    aggs = [
        pl.len().alias("n_runs"),
        pl.col("best_cost").mean().alias("mean_best_cost"),
        pl.col("best_cost").std().alias("std_best_cost"),
        pl.col("best_cost").min().alias("min_best_cost"),
        pl.col("time_to_solution").mean().alias("mean_time"),
        pl.col("time_to_solution").std().alias("std_time"),
    ]

    optional = {
        "approx_ratio": ("mean_approx_ratio", "std_approx_ratio"),
        "random_adj_ratio": ("mean_random_adj_ratio", "std_random_adj_ratio"),
        "time_to_threshold": ("mean_time_to_threshold", "std_time_to_threshold"),
        "time_to_stabilize": ("mean_time_to_stabilize", "std_time_to_stabilize"),
        "proportion_optimal": ("mean_proportion_optimal", "std_proportion_optimal"),
        "n_circuit_executions": ("mean_circuit_executions", "std_circuit_executions"),
    }
    for col, (mean_name, std_name) in optional.items():
        if col in df.columns:
            aggs += [
                pl.col(col).mean().alias(mean_name),
                pl.col(col).std().alias(std_name),
            ]

    for col, (sum_name, rate_name) in {
        "reached_optimal": ("n_runs_reached_optimal", "success_rate"),
        "threshold_reached": ("n_runs_reached_threshold", "threshold_rate"),
        "stabilized": ("n_runs_stabilized", "stabilize_rate"),
    }.items():
        if col in df.columns:
            aggs += [
                pl.col(col).sum().alias(sum_name),
                pl.col(col).mean().alias(rate_name),
            ]

    return df.group_by(group_keys).agg(aggs)


def aggregate_by_experiment(aggregated: pl.DataFrame) -> pl.DataFrame:
    """
    Further aggregates over instances, grouped by (config_id, algorithm,
    problem_name). Computes instance-level success metrics.

    Args:
        aggregated: DataFrame returned by aggregate().

    Returns:
        DataFrame with one row per (config_id, algorithm, problem_name).
    """
    aggs = [pl.col("n_runs").sum()]

    for col in [
        "mean_best_cost",
        "mean_time",
        "mean_approx_ratio",
        "mean_random_adj_ratio",
        "success_rate",
        "threshold_rate",
    ]:
        if col in aggregated.columns:
            aggs.append(pl.col(col).mean().alias(f"overall_{col}"))

    for col in ["success_rate", "threshold_rate"]:
        if col in aggregated.columns:
            aggs += [
                (pl.col(col) == 1.0)
                .sum()
                .alias(f"n_instances_{col.replace('_rate', '')}_100pct"),
                (pl.col(col) > 0.0)
                .sum()
                .alias(f"n_instances_{col.replace('_rate', '')}_any"),
            ]

    return aggregated.group_by(["config_id", "algorithm", "problem_name"]).agg(aggs)


def aggregate_by_config(df: pl.DataFrame) -> pl.DataFrame:
    """
    One row per (encoding, n_cities, instance_id) — aggregates across the
    n_runs_per_instance repeats. Requires add_convergence_metrics() to have
    been applied first (uses approx_ratio, iter_to_threshold, roughness).

    Args:
        df: DataFrame from add_convergence_metrics().

    Returns:
        Aggregated DataFrame, sorted by (encoding, n_cities, instance_id).
    """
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


# ------------------------------------------------------------------
# Output
# ------------------------------------------------------------------


def print_summary(aggregated: pl.DataFrame, by_instance: bool = False):
    """
    Prints a summary table to the terminal.

    Args:
        aggregated:  DataFrame returned by aggregate().
        by_instance: if True, prints per-instance rows.
                     if False, prints experiment-level aggregation
                     (via aggregate_by_experiment).
    """
    df = (
        aggregated.sort(["config_id", "instance_id"])
        if by_instance
        else aggregate_by_experiment(aggregated).sort("config_id")
    )
    cols = [c for c in df.columns if c != "config_id"]
    print("\n=== " + ("Per-Instance" if by_instance else "Experiment") + " Summary ===")
    with pl.Config(tbl_rows=100, tbl_cols=20, fmt_str_lengths=30):
        print(df.select(cols))


def write_parquet(df: pl.DataFrame, path: str):
    """Writes a DataFrame (run-level or aggregated) to Parquet."""
    df.write_parquet(path)
    print(f"Exported to {path}")


def write_csv(df: pl.DataFrame, path: str):
    """
    Writes a DataFrame (run-level or aggregated) to CSV. List columns are
    serialized to JSON strings first, since CSV has no native list type.

    Args:
        df:   DataFrame to export.
        path: output file path.
    """
    list_cols = [c for c, t in df.schema.items() if isinstance(t, pl.List)]
    if list_cols:
        df = df.with_columns(
            [
                pl.col(c).map_elements(json.dumps, return_dtype=pl.Utf8)
                for c in list_cols
            ]
        )
    df.write_csv(path)
    print(f"Exported to {path}")


# ------------------------------------------------------------------
# Filtering
# ------------------------------------------------------------------


def filter_runs(
    df: pl.DataFrame, algorithm: str | None = None, problem_name: str | None = None
) -> pl.DataFrame:
    """
    Returns a filtered run DataFrame for a subset of algorithms or problems.

    Args:
        df:           run-level DataFrame.
        algorithm:    filter to this algorithm name.
        problem_name: filter to this problem name.

    Returns:
        Filtered DataFrame.
    """
    if algorithm:
        df = df.filter(pl.col("algorithm") == algorithm)
    if problem_name:
        df = df.filter(pl.col("problem_name") == problem_name)
    return df
