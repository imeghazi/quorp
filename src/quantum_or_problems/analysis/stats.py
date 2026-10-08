"""
quantum_or_problems/analysis/stats.py
"""

import json

import numpy as np
import polars as pl

GROUP_KEYS = ["config_id", "algorithm", "problem_name", "problem_size", "instance_id"]

# colonne run-level -> suffixe des colonnes mean_/std_ produites par aggregate()
MEAN_STD = {
    "final_best_cost": "best_cost",
    "time_to_solution": "time",
    "approx_ratio": "approx_ratio",
    "random_adj_ratio": "random_adj_ratio",
    "proportion_optimal": "proportion_optimal",
    "num_circuit_executions": "circuit_executions",
    "iter_to_threshold": "iter_to_threshold",
    "iter_to_stabilize": "iter_to_stabilize",
    "time_to_threshold": "time_to_threshold",
    "time_to_stabilize": "time_to_stabilize",
}

# colonne booléenne -> (nom du compteur, nom du taux)
RATES = {
    "reached_optimal": ("n_runs_reached_optimal", "success_rate"),
    "threshold_reached": ("n_runs_reached_threshold", "threshold_rate"),
    "stabilized": ("n_runs_stabilized", "stabilize_rate"),
}


# ------------------------------------------------------------------
# Run-level metrics
# ------------------------------------------------------------------

_CONVERGENCE_DTYPE = pl.Struct(
    {
        "n_iterations": pl.Int64,
        "iter_to_threshold": pl.Int64,
        "iter_to_stabilize": pl.Int64,
        "stabilized": pl.Boolean,
    }
)


def _convergence(row: dict, threshold_ratio: float, patience: int, rel_tol: float):
    """Toutes les métriques basées sur l'historique, en une passe.

    best_cost_history est brut : on applique cum_min ici, une seule fois.
    Les indices renvoyés sont des NOMBRES d'itérations (index + 1).
    """
    h = row["best_cost_history"]
    if h is None or len(h) == 0:
        return {
            "n_iterations": None,
            "iter_to_threshold": None,
            "iter_to_stabilize": None,
            "stabilized": None,
        }

    rm = np.minimum.accumulate(np.asarray(h, dtype=float))
    n = len(rm)

    hit = np.flatnonzero(rm <= threshold_ratio * row["optimal_cost"])
    iter_to_threshold = int(hit[0]) + 1 if hit.size else None

    prev = rm[:-1]
    denom = np.where(np.abs(prev) > 1e-12, np.abs(prev), 1.0)
    improved = np.flatnonzero((prev - rm[1:]) / denom > rel_tol)
    last = int(improved[-1]) + 1 if improved.size else 0

    return {
        "n_iterations": n,
        "iter_to_threshold": iter_to_threshold,
        "iter_to_stabilize": last + 1,
        "stabilized": (n - 1 - last) >= patience,
    }


def _proportion_optimal(counts_json, optimal_cost, cost_fn, tol=1e-6):
    if counts_json is None or optimal_cost is None:
        return None
    counts = json.loads(counts_json)
    total = sum(counts.values())
    if total == 0:
        return None
    hits = sum(v for k, v in counts.items() if abs(cost_fn(k) - optimal_cost) < tol)
    return hits / total


def add_run_metrics(
    df: pl.DataFrame,
    threshold_ratio: float = 1.05,
    patience: int = 5,
    rel_tol: float = 1e-4,
    tol: float = 1e-6,
    cost_fn=None,
    random_cost: float | None = None,
) -> pl.DataFrame:
    """
    Ajoute toutes les métriques dérivées, une ligne par run.

    threshold_ratio : "within 5% of optimal" -> 1.05 (cost <= ratio * optimal).
    cost_fn         : callable(bitstring) -> float, pour proportion_optimal.
    random_cost     : coût moyen d'une solution aléatoire, pour random_adj_ratio.

    Colonnes ajoutées : approx_ratio, reached_optimal, threshold_reached,
    n_iterations, iter_to_threshold, iter_to_stabilize, stabilized,
    time_to_threshold, time_to_stabilize (+ random_adj_ratio, proportion_optimal).

    Les temps sont une approximation : time_to_solution * iter / n_iterations
    (temps supposé uniforme par itération).
    """
    best, opt = pl.col("final_best_cost"), pl.col("optimal_cost")

    df = df.with_columns(
        (best / opt).alias("approx_ratio"),
        (best <= opt + tol).alias("reached_optimal"),
        (best <= threshold_ratio * opt).alias("threshold_reached"),
        pl.struct("best_cost_history", "optimal_cost")
        .map_elements(
            lambda r: _convergence(r, threshold_ratio, patience, rel_tol),
            return_dtype=_CONVERGENCE_DTYPE,
        )
        .alias("_conv"),
    ).unnest("_conv")

    frac = lambda c: pl.col("time_to_solution") * pl.col(c) / pl.col("n_iterations")
    df = df.with_columns(
        frac("iter_to_threshold").alias("time_to_threshold"),
        frac("iter_to_stabilize").alias("time_to_stabilize"),
    )

    if random_cost is not None:
        denom = random_cost - opt
        df = df.with_columns(
            pl.when(denom.abs() > 1e-10)
            .then((random_cost - best) / denom)
            .otherwise(1.0)
            .alias("random_adj_ratio")
        )

    if cost_fn is not None:
        df = df.with_columns(
            pl.struct("final_counts", "optimal_cost")
            .map_elements(
                lambda r: _proportion_optimal(
                    r["final_counts"], r["optimal_cost"], cost_fn
                ),
                return_dtype=pl.Float64,
            )
            .alias("proportion_optimal")
        )
    return df


# ------------------------------------------------------------------
# Aggregation
# ------------------------------------------------------------------


def aggregate(df: pl.DataFrame) -> pl.DataFrame:
    """
    Une ligne par (config_id, algorithm, problem_name, problem_size, instance_id).
    Pour chaque colonne de MEAN_STD présente : mean_<x>, std_<x>.
    Pour chaque colonne de RATES présente : compteur et taux.
    """
    aggs = [
        pl.len().alias("n_runs"),
        pl.col("final_best_cost").min().alias("min_best_cost"),
    ]
    for col, name in MEAN_STD.items():
        if col in df.columns:
            aggs += [
                pl.col(col).mean().alias(f"mean_{name}"),
                pl.col(col).std().alias(f"std_{name}"),
            ]
    for col, (n_name, rate_name) in RATES.items():
        if col in df.columns:
            aggs += [
                pl.col(col).sum().alias(n_name),
                pl.col(col).mean().alias(rate_name),
            ]
    return df.group_by(GROUP_KEYS).agg(aggs).sort(GROUP_KEYS)


def summarize(
    stats: pl.DataFrame,
    by: tuple[str, ...] | list[str] = ("config_id", "algorithm", "problem_name"),
) -> pl.DataFrame:
    """
    Agrège la table `stats` (sortie de aggregate) sur les instances.
    Moyenne des mean_* et des taux, somme de n_runs, et pour chaque taux
    le nombre d'instances à 100 % / avec au moins un succès.
    Remplace aussi la cellule "agg_by_algo" : summarize(stats, by=["algorithm"]).
    """
    mean_cols = [c for c in stats.columns if c.startswith("mean_")]
    rate_cols = [r for _, r in RATES.values() if r in stats.columns]

    aggs = [pl.col("n_runs").sum(), pl.len().alias("n_instances")]
    aggs += [pl.col(c).mean().alias(f"overall_{c}") for c in mean_cols + rate_cols]
    for r in rate_cols:
        aggs += [
            (pl.col(r) == 1.0).sum().alias(f"n_instances_{r}_100pct"),
            (pl.col(r) > 0.0).sum().alias(f"n_instances_{r}_any"),
        ]
    return stats.group_by(list(by)).agg(aggs).sort(list(by))
