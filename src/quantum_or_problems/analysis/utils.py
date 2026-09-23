"""
quantum_or_problems/analysis/merge_parquet.py

"""

import re

import polars as pl
from quantum_or_lib.benchmarking import io
from quantum_or_lib.benchmarking.config import OutputFormat


def n_cities_from_instance_id(instance_id: str) -> int:
    """'random_n16_seed3' -> 16"""
    match = re.search(r"_n(\d+)_", instance_id)
    if match is None:
        raise ValueError(f"Cannot extract n_cities from instance_id={instance_id!r}")
    return int(match.group(1))


def seed_from_instance_id(instance_id: str) -> int | None:
    """'random_n16_seed3' -> 3. Returns None if no seed suffix is present."""
    match = re.search(r"_seed(\d+)$", instance_id)
    return int(match.group(1)) if match else None


def encoding_from_algorithm(algorithm: str) -> str:
    """'FVQE-lehmer-noCX' -> 'lehmer'"""
    parts = algorithm.split("-")
    if len(parts) < 2:
        raise ValueError(f"Cannot extract encoding from algorithm={algorithm!r}")
    return parts[1]


def merge_experiment(
    uid: str,
    experiment_name: str,
    n_shards: int,
    output_dir: str = "./experiments/",
    delete_shards: bool = False,
) -> pl.DataFrame:
    """
    Merges all Parquet shards for a given uid/experiment_name/n_shards into
    one run-level Parquet file. Thin wrapper around io.merge_shards, fixed
    to Parquet since that's the only format this repo works with.

    Args:
        uid:              run identifier shared by all shards (e.g.
                          SLURM_ARRAY_JOB_ID).
        experiment_name:  experiment name used by the shards.
        n_shards:         total number of shards expected (raises if any
                          are missing — see io.merge_shards).
        output_dir:       directory containing the shard files.
        delete_shards:    if True, deletes individual shard files after merging.

    Returns:
        Merged run-level DataFrame, as written to disk (histories still a
        nested struct column — see load_runs() for an analysis-ready frame).
    """
    return io.merge_shards(
        output_dir=output_dir,
        uid=uid,
        experiment_name=experiment_name,
        n_shards=n_shards,
        fmt=OutputFormat.PARQUET,
        delete_shards=delete_shards,
    )


def explode_indexed(
    df: pl.DataFrame,
    list_cols: dict[str, str],
    *,
    index_name: str = "index",
    series_col: str = "encoding",
    id_cols: tuple[str, ...] = ("instance_id", "n_cities"),
) -> pl.DataFrame:
    """
    Unpacks one or more parallel list columns (same length per row, e.g.
    "local_influence_exact" and "local_influence_estimated", or a single
    "spectral_weights") into long format: one row per (id_cols, series,
    index_name), with a `series` column built as "<encoding>_<variant>",
    and a single `value` column.

    Args:
        df:          nested DataFrame, one row per (instance, encoding).
        list_cols:   mapping of {variant_name: list_column_name}, e.g.
                    {"exact": "local_influence_exact",
                     "estimated": "local_influence_estimated"}.
                    Use a single entry for columns with no estimated
                    counterpart (e.g. {"exact": "spectral_weights"}).
        index_name:  name of the exploded position column, e.g.
                    "qubit_index" or "degree".
        series_col:  column in `df` holding the base series name (e.g.
                    "encoding"); combined with each variant to build
                    "series" ("<encoding>_<variant>").
        id_cols:     columns to carry through untouched.

    Returns:
        Long-format DataFrame with columns: *id_cols, "series", index_name,
        "value".
    """
    return pl.concat(
        [
            df.select(*id_cols, series_col, list_col)
            .rename({list_col: "value"})
            .with_columns(
                (pl.col(series_col) + f"_{variant}").alias("series"),
                pl.int_ranges(pl.col("value").list.len()).alias(index_name),
            )
            .drop(series_col)
            .explode("value", index_name)
            for variant, list_col in list_cols.items()
        ],
        how="vertical_relaxed",
    )


def aggregate_over(
    df: pl.DataFrame,
    key_columns: tuple[str, ...] | str,
    value_columns: tuple[str, ...] | str,
    keep_columns: tuple[str, ...] | str = (),
    agg: str = "mean",
) -> pl.DataFrame:
    """
    Collapses rows sharing the same key_columns into one row per group,
    aggregating each column in value_columns with `agg`.

    Scalar value columns are aggregated directly. List value columns (e.g.
    tuples of per-qubit influence) are aggregated element-wise: each
    position in the list is averaged independently across rows of the
    group, and the result is a list of the same length.

    Args:
        df:            long-format DataFrame.
        key_columns:   columns to group by. A single string is accepted.
        value_columns: columns to aggregate (scalar or List dtype). A
                      single string is also accepted.
        keep_columns:  columns to carry through untouched via .first()
                      (must be constant within each group), e.g.
                      ("n_cities",). A single string is also accepted.
                      Anything not in key_columns, value_columns, or
                      keep_columns is dropped.
        agg:           name of a pl.Expr aggregation method
                      ("mean", "median", "sum", "min", "max", "std", ...).

    Returns:
        DataFrame with key_columns, keep_columns, the aggregated
        value_columns, and "n_instances".
    """
    if isinstance(key_columns, str):
        key_columns = (key_columns,)
    if isinstance(value_columns, str):
        value_columns = (value_columns,)
    if isinstance(keep_columns, str):
        keep_columns = (keep_columns,)
    key_columns = list(key_columns)
    value_columns = list(value_columns)
    keep_columns = list(keep_columns)

    list_cols = [c for c in value_columns if isinstance(df.schema[c], pl.List)]
    scalar_cols = [c for c in value_columns if c not in list_cols]

    def agg_expr(col: str) -> pl.Expr:
        try:
            return getattr(pl.col(col), agg)()
        except AttributeError:
            raise ValueError(f"Unsupported agg {agg!r}: not a pl.Expr method.")

    keep_exprs = [pl.col(c).first().alias(c) for c in keep_columns]

    result = None
    if scalar_cols:
        exprs = [agg_expr(c).alias(c) for c in scalar_cols]
        result = (
            df.group_by(key_columns)
            .agg(*exprs, *keep_exprs, pl.len().alias("n_instances"))
            .sort(key_columns)
        )

    for c in list_cols:
        idx_col = f"__{c}_idx"
        exploded = (
            df.select(*key_columns, c)
            .with_columns(pl.int_ranges(pl.col(c).list.len()).alias(idx_col))
            .explode(c, idx_col)
        )
        per_index = (
            exploded.group_by(key_columns + [idx_col])
            .agg(agg_expr(c).alias(c))
            .sort(key_columns + [idx_col])
        )
        reconstructed = per_index.group_by(key_columns, maintain_order=True).agg(
            pl.col(c)
        )

        if result is None:
            base = df.group_by(key_columns).agg(
                *keep_exprs, pl.len().alias("n_instances")
            )
            result = base.join(reconstructed, on=key_columns).sort(key_columns)
        else:
            result = result.join(reconstructed, on=key_columns)

    return result


def load_runs(path: str) -> pl.DataFrame:
    """
    Loads a runs Parquet (1 row = 1 run) into an analysis-ready DataFrame:
    histories flattened into top-level columns, encoding/n_cities/
    instance_seed parsed from algorithm/instance_id.

    histories is a native Parquet struct (energy_history, best_cost_history,
    n_circuit_executions_history, counts_history) — struct.unnest() promotes
    its fields to top-level columns directly, no JSON decoding needed.

    best_cost_history stays raw (per-iteration minimum, not yet a running
    minimum) — add_convergence_metrics() applies cum_min where needed.

    Args:
        path: path to a runs Parquet file (single shard or merged).

    Returns:
        DataFrame with histories unnested and encoding/n_cities/instance_seed
        columns added.
    """
    df = pl.read_parquet(path)

    if "histories" in df.columns:
        df = df.unnest("histories")

    instance_ids = df["instance_id"].to_list()
    algorithms = df["algorithm"].to_list()

    df = df.with_columns(
        pl.Series("encoding", [encoding_from_algorithm(a) for a in algorithms]),
        pl.Series(
            "n_cities",
            [n_cities_from_instance_id(i) for i in instance_ids],
            dtype=pl.Int64,
        ),
        pl.Series(
            "instance_seed",
            [seed_from_instance_id(i) for i in instance_ids],
            dtype=pl.Int64,
        ),
    )

    return df


def time_to_threshold(
    df: pl.DataFrame,
    threshold: float = 0.05,
    *,
    minimize: bool = True,
) -> pl.DataFrame:
    """
    For each row, finds the first iteration index at which
    best_cost_history reaches within `threshold` of optimal_cost.

    For minimize=True: convergence when
        best_cost <= optimal_cost + (1 - threshold) * |optimal_cost|
    (i.e. within threshold fraction of optimal, cost close enough to the
    minimum). For minimize=False, the inequality is flipped.

    Args:
        df:        DataFrame with "histories" (struct containing
                   "best_cost_history") and "optimal_cost" columns.
        threshold: convergence fraction, e.g. 0.95.
        minimize:  whether lower best_cost is better.

    Returns:
        df with an added "time_to_threshold" column (Int64, null if the
        threshold is never reached).
    """

    def _find_index(struct_val: dict, optimal: float) -> int | None:
        history = struct_val["best_cost_history"]
        if history is None or optimal is None:
            return None
        cost_limit = (1 + threshold) * optimal
        for i, cost in enumerate(history):
            if cost is None:
                continue
            if minimize:
                if cost <= cost_limit:
                    return i
            else:
                if cost >= cost_limit:
                    return i
        return None

    return df.with_columns(
        pl.struct(["histories", "optimal_cost"])
        .map_elements(
            lambda s: _find_index(s["histories"], s["optimal_cost"]),
            return_dtype=pl.Int64,
        )
        .alias("time_to_threshold")
    )
