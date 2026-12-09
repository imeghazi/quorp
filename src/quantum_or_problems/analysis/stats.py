"""
quantum_or_problems/analysis/stats.py
"""

import json

import numpy as np
import polars as pl

# One row of aggregate() per (experiment, algorithm, instance); run_tag and
# experiment are used when present (load_results), so several runs or
# experiments loaded together are never mixed up.
GROUP_KEYS = ["run_tag", "experiment", "algorithm", "problem_size", "instance_id"]


def _keys(df: pl.DataFrame, keys) -> list[str]:
    return [k for k in keys if k in df.columns]

# colonne run-level -> suffixe des colonnes mean_/std_ produites par aggregate()
MEAN_STD = {
    "final_best_cost": "best_cost",
    "gap_pct": "gap_pct",
    "num_qubits": "qubits",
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

    # Without an optimum (none known or computed), no threshold: null.
    optimal = row["optimal_cost"]
    hit = np.flatnonzero(rm <= threshold_ratio * optimal) if optimal is not None else np.array([])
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

    Runs sans optimal_cost (aucun optimum connu ni calculé) : les métriques
    relatives à l'optimum sont nulles, les autres (stabilisation) restent.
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
    Une ligne par (run_tag, experiment, algorithm, problem_size, instance_id)
    (run_tag / experiment seulement si présents).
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
    keys = _keys(df, GROUP_KEYS)
    return df.group_by(keys).agg(aggs).sort(keys)


def summarize(
    stats: pl.DataFrame,
    by: tuple[str, ...] | list[str] = ("algorithm", "problem_size"),
) -> pl.DataFrame:
    """
    Agrège la table `stats` (sortie de aggregate) sur les instances.
    Moyenne (overall_*) et écart-type entre instances (std_overall_*) des
    mean_* et des taux, somme de n_runs, et pour chaque taux le nombre
    d'instances à 100 % / avec au moins un succès.
    Remplace aussi la cellule "agg_by_algo" : summarize(stats, by=["algorithm"]).
    """
    mean_cols = [c for c in stats.columns if c.startswith("mean_")]
    rate_cols = [r for _, r in RATES.values() if r in stats.columns]

    aggs = [pl.col("n_runs").sum(), pl.len().alias("n_instances")]
    aggs += [pl.col(c).mean().alias(f"overall_{c}") for c in mean_cols + rate_cols]
    aggs += [pl.col(c).std().alias(f"std_overall_{c}") for c in mean_cols + rate_cols]
    for r in rate_cols:
        aggs += [
            (pl.col(r) == 1.0).sum().alias(f"n_instances_{r}_100pct"),
            (pl.col(r) > 0.0).sum().alias(f"n_instances_{r}_any"),
        ]
    keys = _keys(stats, by)
    return stats.group_by(keys).agg(aggs).sort(keys)


# ---------------------------------------------------------------------------
# Equal-budget comparisons (anytime curves cut at a reference's budget)
# ---------------------------------------------------------------------------


def _cost_at_moves(x: dict, k: int, final_cost: float) -> float:
    """Best cost after at most k recentering / 2-opt moves of one run."""
    if "move_costs" in x:  # TwoOptDescent: cost after each move
        costs = x["move_costs"]
        return float(costs[min(k, len(costs) - 1)])
    if "round_best_costs" in x:  # Iterative*: round r follows r moves
        return float(min(x["round_best_costs"][: k + 1]))
    return float(final_cost)


def _cost_at_evals(x: dict, budget: float, final_cost: float, histories: dict) -> float:
    """Best cost found within `budget` cost evaluations (NaN if none fits)."""
    if "round_cost_evals" in x:  # Iterative
        ok = [c for c, e in zip(x["round_best_costs"], x["round_cost_evals"]) if e <= budget]
        return float(min(ok)) if ok else float("nan")
    if "restart_evals" in x:  # GRASP: best after each restart
        ok = [c for c, e in zip(histories["best_cost_history"], x["restart_evals"]) if e <= budget]
        return float(ok[-1]) if ok else float("nan")
    if "n_samples" in x and histories.get("best_cost_history"):  # PBIL / FVQE: one batch per iteration
        best = histories["best_cost_history"]
        per_iter = x["n_samples"] / (len(best) + 1)
        k = int(budget // per_iter)
        return float(min(best[:k])) if k >= 1 else float("nan")
    total = x.get("n_cost_evals_total", x.get("n_cost_evals"))
    return float(final_cost) if total is not None and total <= budget else float("nan")


def cut_at_budget(
    runs: pl.DataFrame,
    ref: str,
    by: str = "moves",
) -> pl.DataFrame:
    """
    Compare every run with its paired reference run at the reference's budget.

    Runs are paired on (instance_id, run_index): same instance and same seed
    (run_seed depends on these only), whichever task or experiment ran them.
    by="moves": the reference's number of moves (extra.n_2opt_moves, e.g.
    IFVQE's recenterings) -> cost of TwoOptDescent after as many 2-opt moves,
    best cost of an Iterative run over its first moves + 1 rounds.
    by="evals": the reference's cost evaluations (extra.n_cost_evals_total)
    -> best cost each run found within that many evaluations (GRASP restarts,
    PBIL/FVQE iterations, Iterative rounds), NaN when its first unit of work
    already exceeds the budget.

    Args:
        runs: load_results() output (with extra as a JSON string, and the
              best_cost_history column when by="evals").
        ref:  label (algorithm column) of the reference algorithm.
        by:   "moves" or "evals".

    Returns:
        runs (all algorithms, the reference included) with columns budget,
        cut_cost and, when optimal_cost is present, cut_gap_pct.

    Raises:
        ValueError: on an unknown `by` or a reference label absent from runs.
    """
    if by not in ("moves", "evals"):
        raise ValueError(f"by must be 'moves' or 'evals', got {by!r}.")
    if ref not in runs["algorithm"].unique().to_list():
        raise ValueError(f"Reference {ref!r} is not among the algorithms of runs.")
    key = "n_2opt_moves" if by == "moves" else "n_cost_evals_total"
    budgets = {
        (r["instance_id"], r["run_index"]): json.loads(r["extra"]).get(key)
        for r in runs.filter(pl.col("algorithm") == ref).iter_rows(named=True)
    }
    hist_cols = [c for c in ("best_cost_history",) if c in runs.columns]
    out_budget, out_cost = [], []
    for r in runs.iter_rows(named=True):
        b = budgets.get((r["instance_id"], r["run_index"]))
        x = json.loads(r["extra"]) if r.get("extra") else {}
        if b is None:
            cost = None
        elif by == "moves":
            cost = _cost_at_moves(x, int(b), r["final_best_cost"])
        else:
            cost = _cost_at_evals(x, b, r["final_best_cost"], {c: r[c] for c in hist_cols})
        out_budget.append(b)
        out_cost.append(cost)
    df = runs.with_columns(
        pl.Series("budget", out_budget, dtype=pl.Float64),
        pl.Series("cut_cost", out_cost, dtype=pl.Float64),
    )
    if "optimal_cost" in df.columns:
        df = df.with_columns(((pl.col("cut_cost") / pl.col("optimal_cost") - 1) * 100).alias("cut_gap_pct"))
    return df
