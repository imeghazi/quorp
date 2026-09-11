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
