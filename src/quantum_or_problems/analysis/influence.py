"""Pure computation logic for Fourier-analytic influence of TSP encodings.
No I/O, no argparse: safe to import from a script or a notebook.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import polars as pl
from quantum_or_lib.experiments import merge_kind, read_merged
from quantum_or_lib.io import OutputFormat, read_frame
from tqdm import tqdm

from quantum_or_problems._optional import require


def label_to_sign(label: str) -> tuple[int, ...]:
    """Binary char string -> tuple in {1,-1}^n. '0' -> +1, '1' -> -1."""
    return tuple(1 if ch == "0" else -1 for ch in label)


def sign_to_label(sign: tuple[int, ...]) -> str:
    """tuple in {1,-1}^n -> binary char string. +1 -> '0', -1 -> '1'."""
    return "".join("0" if sign[i] == 1 else "1" for i in range(len(sign)))


def compute_total_influence(encoding, n_cities: int, problem, max_memory_mb):
    """Exact local influences, normalized Fourier weights, and total influence
    via the fast Walsh-Hadamard transform."""
    num_qubit = encoding.num_qubits(n_cities)
    required_mb = (2**num_qubit * 8) / (1024**2)
    if required_mb > max_memory_mb:
        raise MemoryError(
            f"Memory limit exceeded: {required_mb:.2f} MB required for {num_qubit} qubits "
            f"(limit: {max_memory_mb} MB)."
        )

    evaluations = np.zeros(2**num_qubit)

    for k in range(2**num_qubit):
        x_str = f"{k:0{num_qubit}b}"[::-1]
        decoded = encoding.decode(x_str, n_cities)
        evaluations[k] = problem.cost(decoded)

    fwht = require("pyfwht", "influence", feature="Influence analysis")
    fourier_coeffs = fwht.fwht(evaluations) / (2**num_qubit)

    local_influences = np.zeros(num_qubit)
    weights_by_degree = np.zeros(num_qubit + 1)

    for k, coef in enumerate(fourier_coeffs):
        coef_sq = coef**2
        degree = k.bit_count()
        weights_by_degree[degree] += coef_sq
        for i in range(num_qubit):
            if k & (1 << i):
                local_influences[i] += coef_sq

    total_influence = sum(d * weights_by_degree[d] for d in range(num_qubit + 1))

    total_variance = np.sum(weights_by_degree[1:])
    normalized_weights = (
        weights_by_degree / total_variance if total_variance > 0 else weights_by_degree
    )

    return local_influences, normalized_weights, total_influence


def estimate_total_influence(
    encoding, n_cities: int, problem, delta: float = 0.01, seed: int | None = None
):
    """Monte-Carlo estimator of total influence I[f] (O'Donnell Def 2.17/2.27).

    Returns (local_influences, total_influence, half_width).
    """
    num_qubit = encoding.num_qubits(n_cities)
    rng = np.random.default_rng(seed)
    L = 2 * math.sqrt(n_cities) + 2
    N = int(np.ceil(L / (delta**2)))

    inf_sum, inf_cnt = np.zeros(num_qubit), np.zeros(num_qubit)

    for _ in range(N):
        x = tuple(1 - 2 * b for b in rng.integers(0, 2, size=num_qubit))
        i = int(rng.integers(num_qubit))
        up = x[:i] + (1,) + x[i + 1 :]
        dn = x[:i] + (-1,) + x[i + 1 :]

        z = (
            (
                problem.cost(encoding.decode(sign_to_label(up), n_cities))
                - problem.cost(encoding.decode(sign_to_label(dn), n_cities))
            )
            / 2.0
        ) ** 2
        inf_sum[i] += z
        inf_cnt[i] += 1

    total_influence = num_qubit * float(inf_sum.sum() / float(N))
    half_width = delta / 2
    local_influences = inf_sum / np.maximum(inf_cnt, 1.0)
    return local_influences, total_influence, half_width


@dataclass
class InfluenceResults:
    """Container for the three tidy Polars dataframes produced by a study."""

    global_df: pl.DataFrame
    local_df: pl.DataFrame
    spectral_df: pl.DataFrame

    def write_parquet(self, out_dir: str = "./data") -> None:
        import os

        os.makedirs(out_dir, exist_ok=True)
        self.global_df.write_parquet(f"{out_dir}/influence_global.parquet")
        self.local_df.write_parquet(f"{out_dir}/influence_local.parquet")
        self.spectral_df.write_parquet(f"{out_dir}/influence_spectral.parquet")


def run_influence_study(
    encodings: list[str],
    target_sizes: list[int],
    problem_generator,
    n_instances: int = 25,
    base_seed: int = 0,
    show_progress: bool = True,
    max_memory_mb: int = 1024,
    max_qubits: int = 24,
) -> InfluenceResults:
    """
    Run the full exact + estimated influence study over `target_sizes`.

    Args:
        encodings:         encoding names (see TSPEncoding.available()).
        target_sizes:      numbers of cities.
        problem_generator: callable(n_cities, seed) -> TSPProblem.
        n_instances:       instances per size (seeds base_seed, base_seed+1...).
        max_memory_mb:     memory limit of one exact transform.
        max_qubits:        encodings needing more qubits at a size are skipped
                           at that size (exact influence enumerates 2^qubits
                           bitstrings), with a warning.
    """
    from quantum_or_problems.problems.travelling_salesman.encodings import TSPEncoding

    global_records, local_records, spectral_records = [], [], []
    total_iterations = len(target_sizes) * n_instances * len(encodings)

    progress = tqdm(
        total=total_iterations,
        desc="Analyzing encodings",
        unit="calc",
        disable=not show_progress,
    )

    for n_cities in target_sizes:
        active_encoding = {}
        for name in encodings:
            enc = TSPEncoding.from_name(name, n_cities)
            if enc.num_qubits(n_cities) > max_qubits:
                warnings.warn(
                    f"Skipping {enc.name} at n={n_cities}: "
                    f"{enc.num_qubits(n_cities)} qubits > max_qubits={max_qubits}."
                )
                progress.update(n_instances)
                continue
            active_encoding[enc.name] = enc

        sums_exact_total = {n: 0.0 for n in active_encoding}
        sums_exact_local = {
            n: np.zeros(enc.num_qubits(n_cities)) for n, enc in active_encoding.items()
        }
        sums_exact_weights = {
            n: np.zeros(enc.num_qubits(n_cities) + 1)
            for n, enc in active_encoding.items()
        }
        sums_est_total = {n: 0.0 for n in active_encoding}
        sums_est_local = {
            n: np.zeros(enc.num_qubits(n_cities)) for n, enc in active_encoding.items()
        }

        for instance_idx in range(n_instances):
            problem = problem_generator(n_cities, base_seed + instance_idx)

            for name, enc in active_encoding.items():
                loc_inf, weights, tot_inf = compute_total_influence(
                    enc, n_cities, problem, max_memory_mb
                )
                loc_inf_est, tot_inf_est, _ = estimate_total_influence(
                    enc, n_cities, problem
                )
                sums_exact_total[name] += tot_inf
                sums_exact_local[name] += loc_inf
                sums_exact_weights[name] += weights
                sums_est_total[name] += tot_inf_est
                sums_est_local[name] += loc_inf_est
                progress.update(1)

        for name in active_encoding:
            _append_records(
                global_records,
                local_records,
                spectral_records,
                encoding_label=f"{name}_exact",
                n_cities=n_cities,
                avg_total=sums_exact_total[name] / n_instances,
                avg_local=sums_exact_local[name] / n_instances,
                avg_weights=sums_exact_weights[name] / n_instances,
            )
            _append_records(
                global_records,
                local_records,
                spectral_records,
                encoding_label=f"{name}_estimated",
                n_cities=n_cities,
                avg_total=sums_est_total[name] / n_instances,
                avg_local=sums_est_local[name] / n_instances,
                avg_weights=None,
            )

    progress.close()

    return InfluenceResults(
        global_df=pl.DataFrame(global_records),
        local_df=pl.DataFrame(local_records),
        spectral_df=pl.DataFrame(spectral_records),
    )


def _append_records(
    global_records,
    local_records,
    spectral_records,
    *,
    encoding_label,
    n_cities,
    avg_total,
    avg_local,
    avg_weights,
):
    global_records.append(
        {"encoding": encoding_label, "n_cities": n_cities, "total_influence": avg_total}
    )
    for i, val in enumerate(avg_local):
        local_records.append(
            {
                "encoding": encoding_label,
                "n_cities": n_cities,
                "qubit_index": i,
                "local_influence": val,
            }
        )
    if avg_weights is not None:
        for d, val in enumerate(avg_weights):
            spectral_records.append(
                {
                    "encoding": encoding_label,
                    "n_cities": n_cities,
                    "degree": d,
                    "weight": val,
                }
            )


# ---------------------------------------------------------------------------
# Influence, computed once per instance (mirrors Benchmark._resolve_optimal_costs)
# ---------------------------------------------------------------------------


def compute_instance_influence(
    ctx, encodings: dict[str, object], max_memory_mb=1024
) -> pl.DataFrame:
    """
    Experiment computation: exact + estimated influence and spectral
    weights for every distinct instance of the shard, for each encoding in
    `encodings`.

    Meant to be attached to an Experiment as a computation, e.g.
    ``computations={"influence": partial(compute_instance_influence,
    encodings=...)}``. The Experiment calls it with its ComputationContext
    and writes the returned frame as ``influence-{i}_of_{n}.{fmt}``.

    Only iterates distinct instance_ids (like ILP ground truth), so with
    sharding.by_instance: each instance is computed
    exactly once in total, on whichever shard owns it, never duplicated
    or skipped.

    One row per (instance, encoding). Per-qubit local influences and
    per-degree spectral weights are kept as native list columns (same
    pattern as `histories` in experiments.records.RUNS_SCHEMA) rather than exploded into
    one row per qubit/degree — Parquet/JSON store them typed, and a single
    row per instance/encoding keeps this joinable 1:1 against the
    benchmark's own run records on instance_id. Spectral weights have no
    Monte-Carlo estimator, so only the exact ones are stored.

    Args:
        ctx:        ComputationContext (uses ctx.instances), or directly a
                   list of WorkItem for standalone use.
        encodings:  mapping of encoding label -> encoding instance to
                   analyze on every instance (independent of whichever
                   encoding the instance itself was generated with).

    Returns:
        Polars DataFrame with columns: instance_id, n_cities, encoding,
        total_influence_exact, total_influence_estimated,
        estimate_half_width, local_influence_exact (list[float]),
        local_influence_estimated (list[float]), spectral_weights (list[float]).
    """
    if hasattr(ctx, "instances"):
        seen_instances = ctx.instances
    else:
        seen_instances = {}
        for item in ctx:
            seen_instances.setdefault(item.instance_id, item.instance)

    records = []
    for instance_id, instance in seen_instances.items():
        n_cities = instance.n_cities
        for encoding_label, encoding in encodings.items():
            total_inf, local_inf, weights = None, None, None
            try:
                local_inf, weights, total_inf = compute_total_influence(
                    encoding, n_cities, instance, max_memory_mb
                )
            except MemoryError:
                num_qubits = encoding.num_qubits(n_cities)
                warnings.warn(
                    f"MemoryError ignored for {encoding_label} with {n_cities} cities {num_qubits} qubits). Exact values will be set to null."
                )
            local_inf_est, total_inf_est, half_width = estimate_total_influence(
                encoding, n_cities, instance
            )
            records.append(
                {
                    "instance_id": instance_id,
                    "n_cities": n_cities,
                    "encoding": encoding_label,
                    "total_influence_exact": float(total_inf)
                    if total_inf is not None
                    else None,
                    "local_influence_exact": [float(x) for x in local_inf]
                    if local_inf is not None
                    else None,
                    "spectral_weights": [float(x) for x in weights]
                    if weights is not None
                    else None,
                    "total_influence_estimated": float(total_inf_est),
                    "estimate_half_width": float(half_width),
                    "local_influence_estimated": [float(x) for x in local_inf_est],
                }
            )

    return pl.DataFrame(records, schema=INFLUENCE_SCHEMA)


# ---------------------------------------------------------------------------
# Influence record schema + I/O. Lives with the influence analysis (not the
# lib) because this schema is specific to influence records. The per-
# experiment sub-folder and shard naming come from the shared lib io, so the
# influence file always sits next to the run records of the same experiment.
# ---------------------------------------------------------------------------

INFLUENCE_SCHEMA = {
    "instance_id": pl.Utf8,
    "n_cities": pl.UInt32,
    "encoding": pl.Utf8,
    "total_influence_exact": pl.Float64,
    "local_influence_exact": pl.List(pl.Float64),
    "spectral_weights": pl.List(pl.Float64),
    "total_influence_estimated": pl.Float64,
    "estimate_half_width": pl.Float64,
    "local_influence_estimated": pl.List(pl.Float64),
}

INFLUENCE_NESTED_COLUMNS = (
    "local_influence_exact",
    "spectral_weights",
    "local_influence_estimated",
)


def read_influence(path, fmt=None) -> pl.DataFrame:
    """
    Read an influence file back into a DataFrame typed to INFLUENCE_SCHEMA.

    Args:
        path: influence file to load.
        fmt:  OutputFormat, or None to infer from the extension.
    """
    return read_frame(path, fmt, schema=INFLUENCE_SCHEMA)


def merge_influence(exp_dir, n_shards, fmt=OutputFormat.PARQUET, delete_shards=False):
    """Merge the influence shards of an experiment folder (generic lib merge)."""
    return merge_kind(exp_dir, "influence", n_shards, fmt, delete_shards)


def read_merged_influence(exp_dir, fmt=None) -> pl.DataFrame:
    """Read the merged influence file of an experiment folder."""
    df = read_merged(exp_dir, "influence", fmt)
    return df.cast({k: v for k, v in INFLUENCE_SCHEMA.items() if k in df.columns})
