"""
quantum_or_problems/analysis/utils.py

Helpers to load, merge and reshape experiment run records for analysis.
"""

import glob
import os
import re

import polars as pl
from quantum_or_lib.experiments import read_merged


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
    """'FVQE-lehmer' (or 'IterativeFVQE-lehmer-num_shots=100') -> 'lehmer'"""
    parts = algorithm.split("-")
    if len(parts) < 2:
        raise ValueError(f"Cannot extract encoding from algorithm={algorithm!r}")
    return parts[1]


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


def experiment_dirs(paths) -> list[str]:
    """
    Experiment folders designated by `paths`: experiment folders, run folders
    (results/<run_tag>, holding one folder per experiment), glob patterns,
    or a list of those.
    """
    import glob

    from quantum_or_lib.experiments import find_manifest
    from quantum_or_lib.io import find_shard_groups

    def is_experiment(d):
        return find_manifest(d) is not None or bool(find_shard_groups(d))

    entries = paths if isinstance(paths, (list, tuple)) else [paths]
    found = []
    for entry in entries:
        entry = os.path.expanduser(str(entry))
        candidates = sorted(glob.glob(entry)) if glob.has_magic(entry) else [entry]
        for d in candidates:
            if not os.path.isdir(d):
                continue
            if is_experiment(d):
                found.append(d)
            else:  # a run folder
                found.extend(
                    os.path.join(d, sub)
                    for sub in sorted(os.listdir(d))
                    if os.path.isdir(os.path.join(d, sub)) and is_experiment(os.path.join(d, sub))
                )
    if not found:
        raise FileNotFoundError(f"No experiment folder in {paths!r}.")
    return list(dict.fromkeys(os.path.normpath(d) for d in found))


def _read_kind(exp_dir: str, kind: str, schema=None, dedup_by=None) -> pl.DataFrame:
    """
    One artifact kind ("runs", "influence"...) of one experiment: the merged
    file, else every shard present, read in memory (nothing is written).
    """
    from quantum_or_lib.io import build_path, find_shard_groups
    from quantum_or_lib.io.frames import read_frame

    try:
        return read_merged(exp_dir, kind)
    except FileNotFoundError:
        pass
    frames = []
    for (k, ext), n in find_shard_groups(exp_dir).items():
        if k != kind:
            continue
        for i in range(n):
            # The writer's own naming (zero-padded from 10 shards: runs-01_of_12).
            path = build_path(exp_dir, "", "", ext, kind=k, shard_id=i, n_shards=n, include_id=False)
            if os.path.exists(path):
                frames.append(read_frame(path, schema=schema))
    if not frames:
        return pl.DataFrame()
    df = pl.concat(frames, how="diagonal_relaxed")
    keys = [k for k in (dedup_by or ()) if k in df.columns]
    return df.unique(subset=keys, keep="first", maintain_order=True) if keys else df


def _read_runs(exp_dir: str) -> pl.DataFrame:
    """Runs of one experiment: the merged file, else every shard present (in memory)."""
    from quantum_or_lib.experiments.records import RUN_KEY, RUNS, RUNS_SCHEMA

    return _read_kind(exp_dir, RUNS, schema=RUNS_SCHEMA, dedup_by=RUN_KEY)


def load_computation(paths, kind: str, *, dedup_by=("instance_id", "encoding")) -> pl.DataFrame:
    """
    Output of an experiment computation (e.g. "influence") for every
    experiment of `paths` (same forms as load_results), in one table.

    Merged files or unmerged shards; adds run_tag, experiment and the
    experiment's name_params (e.g. size). Rows are deduplicated on
    `dedup_by` within each experiment (a shard re-run writes them again).
    """
    frames = []
    for exp_dir in experiment_dirs(paths):
        df = _read_kind(exp_dir, kind, dedup_by=dedup_by)
        if df.is_empty():
            continue
        manifest = _manifest(exp_dir)
        cols = [
            pl.lit(os.path.basename(os.path.dirname(exp_dir))).alias("run_tag"),
            pl.lit(os.path.basename(exp_dir)).alias("experiment"),
        ]
        for key, value in (manifest.get("name_params") or {}).items():
            if key not in df.columns:
                cols.append(pl.lit(value).alias(key))
        frames.append(df.with_columns(cols))
    if not frames:
        raise FileNotFoundError(f"No '{kind}' output under {paths!r}.")
    return pl.concat(frames, how="diagonal_relaxed")


def _resolve_file(path: str, exp_dir: str, spec_file: str | None) -> str:
    """An instance path of a spec: as is, else relative to the spec's folder
    or to a parent of the experiment folder (the folder qor ran from)."""
    if os.path.isabs(path) or os.path.exists(path):
        return path
    bases = [os.path.dirname(spec_file)] if spec_file else []
    d = os.path.abspath(exp_dir)
    while os.path.dirname(d) != d:
        d = os.path.dirname(d)
        bases.append(d)
    for base in bases:
        candidate = os.path.join(base, path)
        if glob.has_magic(candidate) and glob.glob(candidate) or os.path.exists(candidate):
            return candidate
    return path


def instance_loader(paths):
    """
    Rebuild the TSP instances of experiments, for analyses that need the
    distances (e.g. locality). Returns a function instance_id -> TSPProblem.

    Reads each experiment's manifest: with `file:` the instance files are
    reloaded (instance id = file name without extension), otherwise random
    instances are regenerated from their size and seed (same seed, same
    instance). No optimum is computed.
    """
    from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem

    files = {}
    for exp_dir in experiment_dirs(paths):
        manifest = _manifest(exp_dir)
        extra = manifest.get("extra") or {}
        params = (extra.get("spec") or {}).get("params") or {}
        source = params.get("file")
        if not source:
            continue
        sources = source if isinstance(source, list) else [source]
        sources = [_resolve_file(str(s), exp_dir, extra.get("spec_file")) for s in sources]
        for f in TSPProblem.instance_files(sources):
            files.setdefault(os.path.splitext(os.path.basename(f))[0], f)
            files.setdefault(os.path.basename(f), f)  # ids of older results

    cache = {}

    def load(instance_id: str):
        if instance_id not in cache:
            if instance_id in files:
                cache[instance_id] = TSPProblem.load(file=files[instance_id])
            else:
                seed = seed_from_instance_id(instance_id)
                if seed is None:
                    raise KeyError(f"Instance {instance_id!r}: no file in the manifests, no seed in the id.")
                cache[instance_id] = TSPProblem.load(
                    size=n_cities_from_instance_id(instance_id), seed=seed
                )
        return cache[instance_id]

    return load


def _manifest(exp_dir: str) -> dict:
    import yaml
    from quantum_or_lib.experiments import find_manifest

    path = find_manifest(exp_dir)
    if path is None:
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _algorithms(manifest: dict) -> dict:
    """{label: config} from a manifest (old manifests: a list with "name")."""
    algos = manifest.get("algorithms") or {}
    if isinstance(algos, list):
        algos = {a.get("name"): a for a in algos}
    return algos


def load_results(paths, *, algorithm_params: bool = False) -> pl.DataFrame:
    """
    Every run of the experiments under `paths` as one analysis-ready table
    (1 row = 1 run), whatever their number or layout: one experiment per
    size, random or file instances, one run or several.

    Unmerged shards are read directly (nothing is written), so results can
    be looked at while jobs still run.

    Added columns:
        run_tag, experiment     where the row comes from
        <name params>           the experiment's grid values (e.g. size)
        algorithm_class         e.g. "IterativeFVQE"
        inner, recenter, loop   tags of the Iterative configs (else null)
        encoding                the config's `encoding` tag, if any
        optimum_source          "known" (opt file or published TSPLIB optimum) / "exact" / "ilp", null without optimum
        gap_pct                 (final_best_cost / optimal_cost - 1) * 100,
                                null without optimum
    plus the history fields (energy_history, best_cost_history, ...) as
    top-level columns. With algorithm_params=True, the configs' run/init
    kwargs from the manifest too (num_shots, max_eval, p, ...).

    Args:
        paths: experiment folder(s), run folder(s) (results/<run_tag>) or
               glob pattern(s), e.g. "results/2026120*".
        algorithm_params: join each config's kwargs as columns.

    Returns:
        The runs, sorted by experiment, algorithm, instance, run index.
    """
    frames = []
    for exp_dir in experiment_dirs(paths):
        runs = _read_runs(exp_dir)
        if runs.is_empty():
            continue
        manifest = _manifest(exp_dir)
        algos = _algorithms(manifest)
        name = os.path.basename(exp_dir)
        cols = [
            pl.lit(manifest.get("run_tag") or os.path.basename(os.path.dirname(exp_dir))).alias("run_tag"),
            pl.lit(name).alias("experiment"),
        ]
        for key, value in (manifest.get("name_params") or {}).items():
            if key not in runs.columns:
                cols.append(pl.lit(value).alias(key))
        runs = runs.with_columns(cols)
        # Where optimal_cost comes from: computed by the method asked
        # (optimum: exact / ilp), else a known optimum (opt file); null
        # when the instance has no optimum.
        params = ((manifest.get("extra") or {}).get("spec") or {}).get("params") or {}
        method = (manifest.get("experiment") or {}).get("optimum") or params.get("optimum")
        if "optimal_cost" in runs.columns:
            runs = runs.with_columns(
                pl.when(pl.col("optimal_cost").is_null()).then(pl.lit(None, dtype=pl.Utf8))
                .otherwise(pl.lit(method or "known")).alias("optimum_source")
            )

        rows = []
        for label in runs["algorithm"].unique().to_list():
            conf = algos.get(label) or {}
            tags = conf.get("tags")
            row = {
                "algorithm": label,
                "algorithm_class": conf.get("class") or label.split("-")[0],
                # From the tags when the manifest has them (no encoding tag:
                # null, e.g. GRASP), else guessed from the label.
                "encoding": tags.get("encoding")
                if tags is not None
                else (label.split("-")[1] if "-" in label else None),
                # Iterative framework (tsp_iterative): inner algorithm,
                # recentering and loop variant ("plain" when untagged).
                "inner": (tags or {}).get("inner"),
                "recenter": (tags or {}).get("recenter"),
                "loop": (tags or {}).get("loop", "plain" if (tags or {}).get("inner") else None),
            }
            if algorithm_params:
                for section in ("init_kwargs", "run_kwargs"):
                    for k, v in (conf.get(section) or {}).items():
                        if isinstance(v, (int, float, str, bool)) or v is None:
                            row.setdefault(k, v)
            rows.append(row)
        runs = runs.join(pl.DataFrame(rows), on="algorithm", how="left")
        frames.append(runs)

    if not frames:
        return pl.DataFrame()
    df = pl.concat(frames, how="diagonal_relaxed")
    if "histories" in df.columns:
        df = df.unnest("histories")
    if "optimal_cost" in df.columns:
        df = df.with_columns(
            ((pl.col("final_best_cost") / pl.col("optimal_cost") - 1) * 100).alias("gap_pct")
        ).with_columns(  # rounding noise of an optimal run -> exactly 0
            pl.when(pl.col("gap_pct").abs() < 1e-9).then(0.0).otherwise(pl.col("gap_pct")).alias("gap_pct")
        )
    sort = [c for c in ("experiment", "algorithm", "instance_id", "run_index") if c in df.columns]
    return df.sort(sort)


def load_runs(path: str) -> pl.DataFrame:
    """
    load_results() plus the legacy columns n_cities (= problem_size) and
    instance_seed (parsed from random instance ids, null for files).

    Args:
        path: experiment folder, run folder, pattern, or a runs Parquet file.
    """
    if os.path.isfile(path):
        df = pl.read_parquet(path)
        if "histories" in df.columns:
            df = df.unnest("histories")
        df = df.with_columns(
            pl.Series("encoding", [encoding_from_algorithm(a) for a in df["algorithm"].to_list()])
        )
    else:
        df = load_results(path)
    return df.with_columns(
        pl.col("problem_size").cast(pl.Int64).alias("n_cities"),
        pl.Series(
            "instance_seed",
            [seed_from_instance_id(i) for i in df["instance_id"].to_list()],
            dtype=pl.Int64,
        ),
    )
