"""
correlation.py
Correlate locality metrics against FVQE convergence metrics.

Expects run-level input (one row per run): analysis.utils.load_results()
passed through stats.add_run_metrics(), i.e. the run columns (algorithm,
instance_id, run_index, problem_size, final_best_cost, optimal_cost,
histories...) plus encoding and the run metrics (approx_ratio,
reached_optimal, time_to_threshold, threshold_reached, time_to_stabilize,
stabilized...).

Convergence metrics used by default:
  - time_to_stabilize   -> speed of convergence
  - approx_ratio        -> quality of the minimum reached

`time_to_threshold` and `n_circuit_executions` are deliberately excluded
from the defaults: the former is mostly null on short runs that never hit
the 95% threshold, and the latter is constant by experimental design
(fixed max iterations), so neither carries usable signal here. Both can
still be passed explicitly via `convergence_cols` if needed.
"""

from __future__ import annotations

import polars as pl
from quantum_or_problems._optional import require


def _stats():
    """scipy.stats, loaded on first use (extra: analysis)."""
    return require("scipy.stats", "analysis", feature="locality/convergence statistics")

DEFAULT_CONVERGENCE_COLS = [
    "time_to_stabilize",
    "approx_ratio",
]


def add_encoding_column(df: pl.DataFrame) -> pl.DataFrame:
    """'FVQE-gray_trotter' -> 'gray_trotter'"""
    if "encoding" in df.columns:
        return df
    return df.with_columns(
        pl.col("algorithm").str.split("-").list.get(1).alias("encoding")
    )


def join_locality_with_runs(
    runs_df: pl.DataFrame, locality_df: pl.DataFrame
) -> pl.DataFrame:
    """
    One row per run, augmented with the locality metrics of its
    (encoding, instance_id).

    NOTE: this deliberately duplicates the locality metric across every
    run of a given (encoding, instance_id) pair (e.g. x3 for 3 runs).
    Do NOT feed the result of this function directly into a Spearman
    correlation against locality — that would pseudo-replicate the
    locality observations. Use `aggregate_to_instance_level` first, or
    use this run-level frame only for run-level analyses that don't
    involve locality (e.g. paired_comparison).
    """
    runs_df = add_encoding_column(runs_df)
    locality_agg = locality_df.group_by(["encoding", "instance_id"]).agg(
        pl.col("locality_ratio").mean().alias("locality_ratio"),
        pl.col("spearman_smallH_vs_cost").mean().alias("spearman_smallH"),
        pl.col("mean_hamming1_cost_diff").mean().alias("mean_hamming1_cost_diff"),
    )
    return runs_df.join(locality_agg, on=["encoding", "instance_id"], how="left")


def aggregate_to_instance_level(
    merged: pl.DataFrame,
    convergence_cols: list[str] | None = None,
) -> pl.DataFrame:
    """
    Collapses a run-level `merged` frame (output of join_locality_with_runs)
    down to one row per (encoding, instance_id), averaging convergence
    metrics across the n_runs. This is the correct input for any
    correlation against locality metrics — it removes the pseudo-
    replication introduced by the run-level join.
    """
    convergence_cols = convergence_cols or DEFAULT_CONVERGENCE_COLS
    convergence_cols = [c for c in convergence_cols if c in merged.columns]

    group_cols = ["encoding", "instance_id"]
    if "problem_size" in merged.columns:
        group_cols.append("problem_size")

    agg_exprs = [
        pl.col("locality_ratio").first(),
        pl.col("spearman_smallH").first(),
        pl.col("mean_hamming1_cost_diff").first(),
        pl.len().alias("n_runs"),
    ]
    agg_exprs += [pl.col(c).mean().alias(c) for c in convergence_cols]

    return merged.group_by(group_cols).agg(agg_exprs).sort(group_cols)


def correlate_locality_vs_convergence(
    df: pl.DataFrame,
    locality_col: str = "locality_ratio",
    convergence_cols: list[str] | None = None,
    by_problem_size: bool = True,
) -> pl.DataFrame:
    """
    Spearman correlation between a locality metric and each convergence
    metric, globally and (optionally) within each problem_size.

    IMPORTANT: `df` must be at instance level (one row per
    encoding x instance_id), e.g. the output of
    `aggregate_to_instance_level`. Passing a run-level frame will
    pseudo-replicate the locality observations and inflate significance.
    """
    convergence_cols = convergence_cols or DEFAULT_CONVERGENCE_COLS
    convergence_cols = [c for c in convergence_cols if c in df.columns]
    missing = set(convergence_cols) - set(df.columns)
    if missing:
        raise ValueError(f"convergence_cols not found in df: {missing}")

    rows = []

    def _corr(sub_df: pl.DataFrame, group_label: str):
        for col in convergence_cols:
            valid = sub_df.select([locality_col, col]).drop_nulls()
            if valid.height < 5:
                rows.append(
                    {
                        "group": group_label,
                        "locality_metric": locality_col,
                        "convergence_metric": col,
                        "n": valid.height,
                        "spearman_rho": None,
                        "spearman_pvalue": None,
                        "note": "n<5, skipped",
                    }
                )
                continue
            rho, p = _stats().spearmanr(valid[locality_col], valid[col])
            rows.append(
                {
                    "group": group_label,
                    "locality_metric": locality_col,
                    "convergence_metric": col,
                    "n": valid.height,
                    "spearman_rho": rho,
                    "spearman_pvalue": p,
                    "note": None,
                }
            )

    _corr(df, "all")
    if by_problem_size and "problem_size" in df.columns:
        for size in df["problem_size"].unique().sort().to_list():
            _corr(df.filter(pl.col("problem_size") == size), f"problem_size={size}")

    return pl.DataFrame(rows)


def correlate_locality_within_encoding(
    df: pl.DataFrame,
    locality_col: str = "locality_ratio",
    convergence_cols: list[str] | None = None,
) -> pl.DataFrame:
    """
    Spearman correlation between a locality metric and each convergence
    metric, computed SEPARATELY within each encoding (across its
    instances). This isolates the effect of locality from the effect of
    "which encoding was used" — the global correlation in
    `correlate_locality_vs_convergence` conflates the two, since
    locality_ratio is largely a property of the encoding itself and
    varies little across instances for a fixed encoding.

    `df` must be at instance level (see `aggregate_to_instance_level`).

    Also reports the within-encoding std of the locality metric: if it's
    very small relative to its overall range, there isn't enough
    variance within that encoding to meaningfully test this correlation,
    and the row should be interpreted with that caveat.
    """
    convergence_cols = convergence_cols or DEFAULT_CONVERGENCE_COLS
    convergence_cols = [c for c in convergence_cols if c in df.columns]

    rows = []
    for enc in df["encoding"].unique().sort().to_list():
        sub = df.filter(pl.col("encoding") == enc)
        locality_std = sub[locality_col].std()
        for col in convergence_cols:
            valid = sub.select([locality_col, col]).drop_nulls()
            if valid.height < 5:
                rows.append(
                    {
                        "encoding": enc,
                        "locality_metric": locality_col,
                        "convergence_metric": col,
                        "n": valid.height,
                        "locality_std_within_encoding": locality_std,
                        "spearman_rho": None,
                        "spearman_pvalue": None,
                        "note": "n<5, skipped",
                    }
                )
                continue
            rho, p = _stats().spearmanr(valid[locality_col], valid[col])
            rows.append(
                {
                    "encoding": enc,
                    "locality_metric": locality_col,
                    "convergence_metric": col,
                    "n": valid.height,
                    "locality_std_within_encoding": locality_std,
                    "spearman_rho": rho,
                    "spearman_pvalue": p,
                    "note": None,
                }
            )

    return pl.DataFrame(rows)


def paired_comparison(
    df: pl.DataFrame,
    metric: str,
    enc_a: str,
    enc_b: str,
    run_index_col: str = "run_index",
) -> dict:
    """
    Wilcoxon signed-rank test comparing enc_a vs enc_b on the same
    metric, paired by instance (and run_index if available).

    `df` should be RUN-LEVEL (not instance-aggregated) so that
    run_index pairing is meaningful. If run_index_col is missing, runs
    are averaged per (encoding, instance_id) before pivoting, and a
    warning note is added to flag that runs were collapsed.
    """
    note = None
    index_cols = ["instance_id"]
    if run_index_col in df.columns:
        index_cols.append(run_index_col)
    else:
        note = f"'{run_index_col}' not in df; averaged runs per instance before pairing"
        df = (
            df.filter(pl.col("encoding").is_in([enc_a, enc_b]))
            .group_by(["encoding", "instance_id"])
            .agg(pl.col(metric).mean())
        )

    pivot = (
        df.filter(pl.col("encoding").is_in([enc_a, enc_b]))
        .pivot(on="encoding", index=index_cols, values=metric)
        .drop_nulls()
    )
    if pivot.height < 2:
        return {
            "metric": metric,
            "enc_a": enc_a,
            "enc_b": enc_b,
            "n_pairs": pivot.height,
            "error": "not enough paired observations",
            "note": note,
        }

    stat, p = _stats().wilcoxon(pivot[enc_a], pivot[enc_b])
    return {
        "metric": metric,
        "enc_a": enc_a,
        "enc_b": enc_b,
        "mean_a": pivot[enc_a].mean(),
        "mean_b": pivot[enc_b].mean(),
        "wilcoxon_stat": stat,
        "wilcoxon_pvalue": p,
        "n_pairs": pivot.height,
        "note": note,
    }


def all_pairwise_comparisons(
    df: pl.DataFrame, metric: str, encodings: list[str]
) -> pl.DataFrame:
    """Runs paired_comparison for every pair of encodings on a given metric."""
    rows = []
    for i in range(len(encodings)):
        for j in range(i + 1, len(encodings)):
            rows.append(paired_comparison(df, metric, encodings[i], encodings[j]))
    return pl.DataFrame(rows)
