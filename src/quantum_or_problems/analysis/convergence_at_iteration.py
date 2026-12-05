"""
convergence_at_iteration.py
Compare encodings by the quality reached after a FIXED number of
iterations, rather than relying on a detected "stabilization" point.

This sidesteps the truncation bias in time_to_stabilize: if runs are cut
off mid-descent, n_iters_to_stabilize can pick up a spurious "last
improvement" near the end of the window rather than a genuine plateau.
Comparing all encodings at the same iteration count avoids that, since
we're not asking "did it stabilize" at all, just "how good was it at
iteration k".

IMPORTANT: `best_cost_history` here must already be a running minimum
(monotone, non-increasing), not the raw per-iteration best_cost the
benchmark stores. Use run_parsing.parse_run_parquet to load runs — it
applies the cum_min automatically. Passing a non-monotone history will
give a "value at iteration k" that isn't a valid convergence floor.
"""

from __future__ import annotations

import polars as pl


def cost_at_iteration(history: list[float] | None, k: int) -> float | None:
    """Value of best_cost_history at iteration k (0-indexed).
    If the run has fewer than k+1 iterations, returns the last available
    value (best_cost_history is non-increasing/plateauing by construction,
    so this is a safe floor rather than an extrapolation)."""
    if history is None or len(history) == 0:
        return None
    idx = min(k, len(history) - 1)
    return history[idx]


def add_cost_at_iteration_columns(
    df: pl.DataFrame,
    iterations: list[int],
    history_col: str = "best_cost_history",
    optimal_col: str = "optimal_cost",
) -> pl.DataFrame:
    """
    Adds one column per requested iteration k, computed on the
    running-minimum of `history_col` (raw per-iteration values are
    turned into a monotone curve internally via cum_min).
    """
    df = df.with_columns(
        pl.col(history_col).list.eval(pl.element().cum_min()).alias("_running_min")
    )
    df = df.with_columns(pl.col("_running_min").list.len().alias("min_history_len"))
    for k in iterations:
        df = df.with_columns(
            pl.col("_running_min")
            .map_elements(
                lambda h, k=k: cost_at_iteration(h, k), return_dtype=pl.Float64
            )
            .alias(f"best_cost_at_iter_{k}")
        )
        df = df.with_columns(
            (pl.col(f"best_cost_at_iter_{k}") / pl.col(optimal_col)).alias(
                f"approx_ratio_at_iter_{k}"
            )
        )
    return df.drop("_running_min")


def coverage_report(
    df: pl.DataFrame, iterations: list[int], encoding_col: str = "encoding"
) -> pl.DataFrame:
    """
    For each encoding and each requested k, reports the fraction of runs
    that actually HAD at least k+1 iterations (i.e. weren't already cut
    short before reaching k). Low coverage for a given k means the
    comparison at that k is unreliable / biased for that encoding.
    """
    rows = []
    for k in iterations:
        agg = (
            df.group_by(encoding_col)
            .agg(
                pl.len().alias("n_runs"),
                (pl.col("min_history_len") > k).sum().alias("n_covered"),
            )
            .with_columns(
                (pl.col("n_covered") / pl.col("n_runs")).alias("coverage_ratio")
            )
            .with_columns(pl.lit(k).alias("iteration"))
        )
        rows.append(agg)
    return pl.concat(rows).sort(["iteration", encoding_col])


def cost_at_iterations(
    df: pl.DataFrame,
    iterations: list[int],
    *,
    history_col: str = "best_cost_history",
    keep: tuple[str, ...] = ("algorithm", "encoding", "problem_size", "instance_id", "run_index"),
    optimal_col: str = "optimal_cost",
) -> pl.DataFrame:
    """
    Format long : une ligne par (run, k), avec les colonnes
    `iteration`, `best_cost`, `approx_ratio`, `covered`.

    - best_cost_history est brut (min par itération), on applique cum_min ici.
    - Si un run a moins de k+1 itérations, on prend sa dernière valeur
      (plancher valide car la courbe est monotone) et `covered` vaut False.
    """
    running_min = pl.col(history_col).list.eval(pl.element().cum_min())
    n = running_min.list.len().cast(pl.Int64)

    return pl.concat(
        [
            df.select(
                *keep,
                pl.col(optimal_col),
                pl.lit(k).alias("iteration"),
                running_min.list.get(
                    pl.min_horizontal(pl.lit(k, dtype=pl.Int64), n - 1),
                    null_on_oob=True,
                ).alias("best_cost"),
                (n > k).alias("covered"),
            )
            for k in iterations
        ]
    ).with_columns((pl.col("best_cost") / pl.col(optimal_col)).alias("approx_ratio"))


def summarize_at_iterations(
    long_df: pl.DataFrame,
    group_cols: tuple[str, ...] = ("encoding",),
    *,
    only_covered: bool = False,
) -> pl.DataFrame:
    """
    Moyenne / écart-type du ratio d'approximation par groupe et par k,
    plus la couverture (fraction de runs ayant réellement atteint k).
    Avec only_covered=True, les runs coupés avant k sont exclus des stats.
    """
    src = long_df.filter(pl.col("covered")) if only_covered else long_df
    return (
        src.group_by([*group_cols, "iteration"])
        .agg(
            pl.len().alias("n_runs"),
            pl.col("approx_ratio").mean().alias("mean_ratio"),
            pl.col("approx_ratio").std().alias("std_ratio"),
            pl.col("best_cost").mean().alias("mean_cost"),
            pl.col("covered").mean().alias("coverage"),
        )
        .sort("iteration", *group_cols)
    )
