"""
scripts/locality.py

Locality metrics for TSP encodings: do bitstrings close in Hamming
distance decode to tours close in cost?

Works directly on distance matrices (not TSPProblem instances) since
locality_report evaluates cost() tens of thousands of times per instance —
avoiding TSPProblem instantiation overhead per sample.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from quantum_or_problems.analysis.utils import n_cities_from_instance_id
from quantum_or_problems._optional import require


def _stats():
    """scipy.stats, loaded on first use (extra: analysis)."""
    return require("scipy.stats", "analysis", feature="locality/convergence statistics")


def tour_cost(tour: list[int], dist_matrix: np.ndarray) -> float:
    n = len(tour)
    return sum(dist_matrix[tour[i], tour[(i + 1) % n]] for i in range(n))


def locality_report(
    encoding,
    n_cities: int,
    dist_matrix: np.ndarray,
    instance_id: str,
    sample_size: int = 2000,
    max_hamming: int = 4,
    seed: int = 0,
) -> dict:
    """
    Locality metrics for one encoding on one real instance.

    - locality_ratio: mean |cost diff| for Hamming-1 neighbors, divided by
      mean |cost diff| for random pairs. Close to 0 = good locality.
    - spearman_smallH_vs_cost: Spearman correlation between Hamming distance
      (restricted to 1..max_hamming) and cost difference. Positive & significant
      = neighborhood structure is preserved for nearby bitstrings.
    """
    rng = np.random.default_rng(seed)
    n_qubits = encoding.num_qubits(n_cities)
    n_states = 2**n_qubits

    cost_cache: dict[str, float] = {}

    def cost_of(bs: str) -> float:
        if bs not in cost_cache:
            cost_cache[bs] = tour_cost(encoding.decode(bs, n_cities), dist_matrix)
        return cost_cache[bs]

    def rand_bitstring() -> str:
        if n_qubits < 63:  # one integer draw (same samples as before)
            return format(rng.integers(0, n_states), f"0{n_qubits}b")
        # 2**n_qubits overflows int64: draw the bits one by one
        return "".join(map(str, rng.integers(0, 2, n_qubits)))

    def flip_bits(bs: str, indices) -> str:
        chars = list(bs)
        for i in indices:
            chars[i] = "1" if chars[i] == "0" else "0"
        return "".join(chars)

    # Hamming-1 neighbors vs. random pairs
    hamming1_diffs, random_diffs = [], []
    for _ in range(sample_size):
        bs = rand_bitstring()
        bit = rng.integers(0, n_qubits)
        hamming1_diffs.append(abs(cost_of(bs) - cost_of(flip_bits(bs, [bit]))))
    for _ in range(sample_size):
        bs1, bs2 = rand_bitstring(), rand_bitstring()
        random_diffs.append(abs(cost_of(bs1) - cost_of(bs2)))

    # Spearman restricted to small Hamming distances (the informative regime)
    hs_small, cs_small = [], []
    for _ in range(sample_size):
        bs = rand_bitstring()
        h = int(rng.integers(1, max_hamming + 1))
        bits = rng.choice(n_qubits, size=h, replace=False)
        hs_small.append(h)
        cs_small.append(abs(cost_of(bs) - cost_of(flip_bits(bs, bits))))
    rho_small, pval_small = _stats().spearmanr(hs_small, cs_small)

    return {
        "encoding": encoding.name,
        "n_cities": n_cities,
        "n_qubits": n_qubits,
        "instance_id": instance_id,
        "mean_hamming1_cost_diff": float(np.mean(hamming1_diffs)),
        "mean_random_cost_diff": float(np.mean(random_diffs)),
        "locality_ratio": float(np.mean(hamming1_diffs) / np.mean(random_diffs)),
        "spearman_smallH_vs_cost": float(rho_small),
        "spearman_smallH_pvalue": float(pval_small),
        "seed": seed,
    }


def locality_report_multi_seed(
    encoding, n_cities, dist_matrix, instance_id, seeds=range(5), **kwargs
) -> pl.DataFrame:
    rows = [
        locality_report(encoding, n_cities, dist_matrix, instance_id, seed=s, **kwargs)
        for s in seeds
    ]
    return pl.DataFrame(rows)


def compute_locality_for_all_configs(
    encodings: list,
    configs: pl.DataFrame,  # columns: encoding (str) -> name, instance_id[, problem_size]
    instance_loader,  # callable(instance_id: str) -> np.ndarray (dist matrix)
    seeds=range(10),
    sample_size: int = 2000,
    max_hamming: int = 4,
) -> pl.DataFrame:
    """
    Computes locality_report for every (encoding, instance_id) pair actually
    present in `configs`, using only the encodings whose .name matches.
    """
    encoding_by_name = {enc.name: enc for enc in encodings}
    dfs = []

    for row in configs.unique().iter_rows(named=True):
        enc_name, instance_id = row["encoding"], row["instance_id"]
        if enc_name not in encoding_by_name:
            continue
        enc = encoding_by_name[enc_name]
        n_cities = row.get("problem_size") or n_cities_from_instance_id(instance_id)
        dist_matrix = instance_loader(instance_id)
        dfs.append(
            locality_report_multi_seed(
                enc,
                n_cities,
                dist_matrix,
                instance_id,
                seeds=seeds,
                sample_size=sample_size,
                max_hamming=max_hamming,
            )
        )

    if not dfs:
        return pl.DataFrame()
    return pl.concat(dfs)
