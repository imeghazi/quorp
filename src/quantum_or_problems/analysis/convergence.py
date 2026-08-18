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
    Adds one column per requested iteration k:
      - best_cost_at_iter_{k}
      - approx_ratio_at_iter_{k}  (best_cost_at_iter_k / optimal_cost)

    Also adds `min_history_len` so you can check coverage: if many runs
    have fewer iterations than your chosen k, the comparison is silently
    using their last value as a floor rather than their true value at k,
    which biases in favor of runs that were cut short. Check this before
    trusting the comparison.
    """
    df = df.with_columns(pl.col(history_col).list.len().alias("min_history_len"))
    for k in iterations:
        df = df.with_columns(
            pl.col(history_col)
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
    return df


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
