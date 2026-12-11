"""Pure computation logic for Fourier-analytic influence of TSP encodings.
No I/O, no argparse: safe to import from a script or a notebook.
"""

from __future__ import annotations

import math
import warnings
import zlib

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


#: Rows decoded per costs_from_bits call (bounds the bit and tour arrays).
_CHUNK = 1 << 17


def _costs(problem, bits: np.ndarray) -> np.ndarray:
    """Costs of the (B, q) bit rows under `problem`'s encoding, by chunks:
    decode_batch + compiled tour costs (TSPProblem.costs_from_bits), or
    row by row without numba."""
    return np.concatenate(
        [problem.costs_from_bits(bits[s : s + _CHUNK]) for s in range(0, len(bits), _CHUNK)]
    )


def compute_total_influence(encoding, n_cities: int, problem, max_memory_mb):
    """Exact local influences, normalized Fourier weights, total influence
    and variance Var[f] (sum of the weights of degree >= 1) via the fast
    Walsh-Hadamard transform.

    normalized_weights[d] = W^d[f] / Var[f] for d >= 1 (they sum to 1);
    normalized_weights[0] is 0: the weight of degree 0 is E[f]^2, not part
    of the variance.

    Returns (local_influences, normalized_weights, total_influence, variance).
    """
    num_qubit = encoding.num_qubits(n_cities)
    required_mb = (2**num_qubit * 8) / (1024**2)
    if required_mb > max_memory_mb:
        raise MemoryError(
            f"Memory limit exceeded: {required_mb:.2f} MB required for {num_qubit} qubits "
            f"(limit: {max_memory_mb} MB)."
        )
    # Before the 2^q evaluations, so a missing extra fails at once.
    fwht = require("pyfwht", "influence", feature="Influence analysis")

    # evaluations[k] = f(x) with x_j = bit j of k (character j of the
    # bitstring), by chunks of k.
    problem = problem.with_encoding(encoding)
    shifts = np.arange(num_qubit, dtype=np.int64)
    evaluations = np.empty(2**num_qubit)
    for start in range(0, 2**num_qubit, _CHUNK):
        k = np.arange(start, min(start + _CHUNK, 2**num_qubit), dtype=np.int64)
        bits = ((k[:, None] >> shifts) & 1).astype(np.uint8)
        evaluations[start : start + len(k)] = problem.costs_from_bits(bits)

    # Explicit CPU backend: AUTO can pick a backend the build has but the
    # node lacks (GPU / OpenMP on cluster nodes) and then fails with
    # "fwht_f64_backend: backend not available".
    fourier_coeffs = fwht.fwht(evaluations, backend=fwht.Backend.CPU) / (2**num_qubit)
    del evaluations
    coef_sq = np.square(fourier_coeffs, out=fourier_coeffs)

    # Inf_i = sum of f^(S)^2 over S containing i: the k with bit i set are
    # the [:, 1, :] slice of the (.., 2, 2^i) view.
    local_influences = np.array(
        [coef_sq.reshape(-1, 2, 2**i)[:, 1, :].sum() for i in range(num_qubit)]
    )
    # |S| of every k (popcount), built by doubling: k < 2^(i+1) = [k, k + 2^i].
    degree = np.zeros(1, dtype=np.uint8)
    for _ in range(num_qubit):
        degree = np.concatenate([degree, degree + 1])
    weights_by_degree = np.bincount(degree, weights=coef_sq, minlength=num_qubit + 1)

    total_influence = float(np.arange(num_qubit + 1) @ weights_by_degree)

    total_variance = float(np.sum(weights_by_degree[1:]))
    normalized_weights = np.zeros(num_qubit + 1)
    if total_variance > 0:
        normalized_weights[1:] = weights_by_degree[1:] / total_variance

    return local_influences, normalized_weights, total_influence, total_variance


def estimate_total_influence(
    encoding, n_cities: int, problem, delta: float = 0.01, seed: int | None = None
):
    """Monte-Carlo estimator of total influence I[f] (O'Donnell Def 2.17/2.27).

    N = ceil((2 sqrt(n_cities) + 2) / delta^2) samples (x, i), each giving
    z = ((f(x^(i->1)) - f(x^(i->-1))) / 2)^2, and I[f] ~ q * mean(z).
    half_width is the empirical 95% confidence half-width of that estimate
    (1.96 * q * std(z) / sqrt(N)): costs are not bounded in [-1, 1], so the
    Boolean-function bounds do not apply.

    Var[f] is estimated from the same evaluations: the 2N points x^(i->1)
    and x^(i->-1) are each uniform (the pairs share all bits but one, so
    they are not independent, which only widens its error a little).

    Returns (local_influences, total_influence, half_width, variance).
    """
    num_qubit = encoding.num_qubits(n_cities)
    rng = np.random.default_rng(seed)
    L = 2 * math.sqrt(n_cities) + 2
    N = int(np.ceil(L / (delta**2)))

    # N uniform x and coordinates i, all at once. Sign +1 is bit 0, so x
    # with x_i = +1 ("up") has bit i at 0, and "dn" has it at 1.
    x = rng.integers(0, 2, size=(N, num_qubit), dtype=np.uint8)
    i = rng.integers(num_qubit, size=N)
    rows = np.arange(N)
    up, dn = x, x.copy()
    up[rows, i] = 0
    dn[rows, i] = 1

    problem = problem.with_encoding(encoding)
    c_up, c_dn = _costs(problem, up), _costs(problem, dn)
    z = ((c_up - c_dn) / 2.0) ** 2
    variance = float(np.var(np.concatenate([c_up, c_dn]), ddof=1))
    inf_sum = np.bincount(i, weights=z, minlength=num_qubit)
    inf_cnt = np.bincount(i, minlength=num_qubit).astype(float)

    total_influence = num_qubit * float(z.mean())
    half_width = 1.96 * num_qubit * float(z.std(ddof=1)) / math.sqrt(N) if N > 1 else math.inf
    local_influences = inf_sum / np.maximum(inf_cnt, 1.0)
    return local_influences, total_influence, half_width, variance


def run_influence_study(
    encodings: list[str],
    sizes: list[int] = (),
    n_instances: int = 25,
    base_seed: int = 0,
    files: list[str] = (),
    max_memory_mb: int = 1024,
    max_qubits: int = 24,
    show_progress: bool = True,
) -> pl.DataFrame:
    """
    Influence of `encodings` on random instances and/or instance files,
    outside any experiment: one row per (instance, encoding), in
    INFLUENCE_SCHEMA (the frame of the experiment computation "influence",
    so the same notebook helpers apply).

    Args:
        encodings:     encoding names (see TSPEncoding.available()), aliases
                       or "all" (see TSPEncoding.resolve_names).
        sizes:         numbers of cities of the random instances.
        n_instances:   random instances per size, seeds base_seed,
                       base_seed + 1, ... (the instances of the experiments
                       with the same size / seed: same instance_id).
        files:         TSPLIB (.tsp) or JSON instance files.
        max_memory_mb: memory limit of one exact transform (above it the
                       exact columns are null, the estimate is kept).
        max_qubits:    no exact values (null, with a warning) for an encoding
                       needing more qubits on an instance: the exact transform
                       evaluates all 2^q bitstrings. The estimate is always
                       computed (a fixed sample, ~ (2 sqrt(n) + 2) 10^4 pairs).
    """
    from quantum_or_problems.problems.travelling_salesman.encodings import TSPEncoding
    from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem

    encodings = TSPEncoding.resolve_names(encodings)
    sources = [{"size": n, "seed": base_seed + i} for n in sizes for i in range(n_instances)]
    sources += [{"file": f} for f in files]
    frames = []
    for source in tqdm(sources, desc="Influence", unit="instance", disable=not show_progress):
        problem = TSPProblem.load(**source)
        selected = {}
        for name in encodings:
            enc = TSPEncoding.from_name(name, problem.n_cities)
            selected[enc.name] = enc
        frames.append(
            compute_instance_influence(
                {problem.instance_id: problem},
                selected,
                max_memory_mb=max_memory_mb,
                max_exact_qubits=max_qubits,
            )
        )
    if not frames:
        return pl.DataFrame(schema=INFLUENCE_SCHEMA)
    return pl.concat(frames)


def summarize_influence(df: pl.DataFrame) -> pl.DataFrame:
    """
    Mean over instances per (n_cities, encoding) of an influence frame:
    total influence (exact, estimated) and total influence / variance
    (scale-free: comparable across instances and sizes), with the number of
    qubits and of instances.
    """
    return (
        df.with_columns(
            qubits=pl.col("local_influence_estimated").list.len(),
            # null when Var[f] = 0 (constant on every sampled bitstring)
            ratio_exact=pl.when(pl.col("variance_exact") > 0).then(
                pl.col("total_influence_exact") / pl.col("variance_exact")
            ),
            ratio_estimated=pl.when(pl.col("variance_estimated") > 0).then(
                pl.col("total_influence_estimated") / pl.col("variance_estimated")
            ),
        )
        .group_by("n_cities", "encoding")
        .agg(
            pl.col("qubits").first(),
            pl.col("instance_id").n_unique().alias("instances"),
            pl.col("total_influence_exact").mean().alias("I_exact"),
            pl.col("total_influence_estimated").mean().alias("I_est"),
            pl.col("estimate_half_width").mean().alias("I_est_hw95"),
            pl.col("ratio_exact").mean().alias("I/Var_exact"),
            pl.col("ratio_estimated").mean().alias("I/Var_est"),
        )
        .sort("n_cities", "encoding")
    )


# ---------------------------------------------------------------------------
# Influence, computed once per instance (mirrors Benchmark._resolve_optimal_costs)
# ---------------------------------------------------------------------------


def compute_instance_influence(
    ctx, encodings: dict[str, object], max_memory_mb=1024, max_exact_qubits=None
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
        ctx:        ComputationContext (uses ctx.instances), a
                   {instance_id: problem} mapping, or a list of WorkItem.
        encodings:  mapping of encoding label -> encoding instance to
                   analyze on every instance (independent of whichever
                   encoding the instance itself was generated with).
        max_memory_mb, max_exact_qubits: above either limit the exact
                   columns are null; the estimate is always computed.

    Returns:
        Polars DataFrame with columns: instance_id, n_cities, encoding,
        total_influence_exact, total_influence_estimated,
        estimate_half_width, local_influence_exact (list[float]),
        local_influence_estimated (list[float]), spectral_weights (list[float]),
        variance_exact, variance_estimated (Var[f] under uniform bitstrings;
        total influence / variance is scale-free).
    """
    if hasattr(ctx, "instances"):
        seen_instances = ctx.instances
    elif isinstance(ctx, dict):
        seen_instances = ctx
    else:
        seen_instances = {}
        for item in ctx:
            seen_instances.setdefault(item.instance_id, item.instance)

    records = []
    for instance_id, instance in seen_instances.items():
        n_cities = instance.n_cities
        for encoding_label, encoding in encodings.items():
            total_inf, local_inf, weights, variance = None, None, None, None
            num_qubits = encoding.num_qubits(n_cities)
            if max_exact_qubits is not None and num_qubits > max_exact_qubits:
                warnings.warn(
                    f"Exact influence skipped for {encoding_label} at n={n_cities} "
                    f"({num_qubits} qubits > {max_exact_qubits}): estimate only.",
                    stacklevel=2,
                )
            else:
                try:
                    local_inf, weights, total_inf, variance = compute_total_influence(
                        encoding, n_cities, instance, max_memory_mb
                    )
                except MemoryError:
                    warnings.warn(
                        f"Exact influence skipped for {encoding_label} at n={n_cities} "
                        f"({num_qubits} qubits: transform over max_memory_mb="
                        f"{max_memory_mb}): estimate only.",
                        stacklevel=2,
                    )
            # Seeded by (instance, encoding): a pair computed on several
            # shards gives identical rows (dropped by read_merged_influence).
            local_inf_est, total_inf_est, half_width, variance_est = estimate_total_influence(
                encoding, n_cities, instance, seed=influence_seed(instance_id, encoding_label)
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
                    "variance_exact": variance,
                    "total_influence_estimated": float(total_inf_est),
                    "estimate_half_width": float(half_width),
                    "local_influence_estimated": [float(x) for x in local_inf_est],
                    "variance_estimated": variance_est,
                }
            )

    return pl.DataFrame(records, schema=INFLUENCE_SCHEMA)


def influence_seed(instance_id: str, encoding_label: str) -> int:
    """Seed of the Monte-Carlo estimator for one (instance, encoding)."""
    return zlib.crc32(f"{instance_id}|{encoding_label}".encode())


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
    "variance_exact": pl.Float64,
    "total_influence_estimated": pl.Float64,
    "estimate_half_width": pl.Float64,
    "local_influence_estimated": pl.List(pl.Float64),
    "variance_estimated": pl.Float64,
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
    """
    Read the merged influence file of an experiment folder, one row per
    (instance, encoding): with one task per run, a pair is computed by every
    task of its instance and encoding, with identical results.
    """
    df = read_merged(exp_dir, "influence", fmt)
    df = df.cast({k: v for k, v in INFLUENCE_SCHEMA.items() if k in df.columns})
    return df.unique(["instance_id", "encoding"], keep="first", maintain_order=True)
