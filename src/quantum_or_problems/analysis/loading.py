# src/quantum_or_problems/analysis/loading.py

import json

import polars as pl

LIST_COLUMNS = ["energy_history", "best_cost_history", "optimal_params"]
STRING_COLUMNS = [
    "best_bitstring",
    "instance_id",
    "algorithm",
    "runner",
    "problem_name",
    "config_id",
    "counts",
]


def load_benchmark_csv(path: str) -> pl.DataFrame:
    """
    Robust replacement for BenchmarkStats.from_csv: forces string dtype on
    columns that can be misinterpreted as numeric (bitstrings look like
    integers until one overflows i128), and parses JSON list columns.
    """
    schema_overrides = {col: pl.Utf8 for col in STRING_COLUMNS}

    df = pl.read_csv(
        path,
        infer_schema_length=10000,
        schema_overrides=schema_overrides,
    )

    for col in LIST_COLUMNS:
        if col in df.columns:
            df = df.with_columns(
                pl.col(col).map_elements(
                    lambda s: json.loads(s) if s and s != "null" else None,
                    return_dtype=pl.List(pl.Float64),
                )
            )

    return df
