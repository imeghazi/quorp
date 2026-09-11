"""Pure computation logic for Fourier-analytic influence of TSP encodings.
No I/O, no argparse: safe to import from a script or a notebook.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import polars as pl
import pyfwht as fwht
from tqdm import tqdm


def label_to_sign(label: str) -> tuple[int, ...]:
    """Binary char string -> tuple in {1,-1}^n. '0' -> +1, '1' -> -1."""
    return tuple(1 if ch == "0" else -1 for ch in label)


def sign_to_label(sign: tuple[int, ...]) -> str:
    """tuple in {1,-1}^n -> binary char string. +1 -> '0', -1 -> '1'."""
    return "".join("0" if sign[i] == 1 else "1" for i in range(len(sign)))


def compute_total_influence(encoding, n_cities: int, problem):
    """Exact local influences, normalized Fourier weights, and total influence
    via the fast Walsh-Hadamard transform."""
    num_qubit = encoding.num_qubits(n_cities)
    evaluations = np.zeros(2**num_qubit)

    for k in range(2**num_qubit):
        x_str = f"{k:0{num_qubit}b}"[::-1]
        decoded = encoding.decode(x_str, n_cities)
        evaluations[k] = problem.cost(decoded)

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
    encodings: dict[str, type],
    target_sizes: list[int],
    problem_generator,
    n_instances: int = 25,
    base_seed: int = 0,
    show_progress: bool = True,
) -> InfluenceResults:
    """Run the full exact + estimated influence study over `target_sizes`.

    NOTE: encoding instantiation rules are hardcoded for now (miller/truncated/
    group/random_tsp/one_hot). To be generalized later.
    """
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
        for name, cls in encodings.items():
            if name in ("group", "truncated", "random_tsp"):
                active_encoding[name] = cls(n_cities)
            elif name == "one_hot":
                if n_cities < 5:
                    active_encoding[name] = cls()
            else:
                active_encoding[name] = cls()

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
                    enc, n_cities, problem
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
