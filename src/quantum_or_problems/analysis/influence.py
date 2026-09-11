import argparse
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pyfwht as fwht
from tqdm import tqdm

from quantum_or_problems.problems.travelling_salesman.encodings import (
    GrayTrotterEncoding,
    GroupEncoding,
    LehmerEncoding,
    MillerEncoding,
    OneHotEncoding,
    RandomTSP,
    TruncatedGroupEncoding,
)
from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem

ENCODINGS = {
    # "one_hot": OneHotEncoding,
    # "lehmer": LehmerEncoding,
    # "gray_trotter": GrayTrotterEncoding,
    # "group": GroupEncoding,
    "miller": MillerEncoding,
    "truncated": TruncatedGroupEncoding,
    # "random_tsp": RandomTSP,
}


def label_to_sign(label: str):
    """Binary char string -> tuple in {1,-1}^n. '0' -> +1, '1' -> -1."""
    return tuple(1 if ch == "0" else -1 for ch in label)


def sign_to_label(sign: str):
    """Binary char string -> tuple in {1,-1}^n. '0' -> +1, '1' -> -1."""
    return "".join("0" if sign[i] == 1 else "1" for i in range(len(sign)))


def compute_total_influence(encoding, n_cities, problem):
    """Computes local influences, normalized Fourier weights, and total influence."""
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
    if total_variance > 0:
        normalized_weights = weights_by_degree / total_variance
    else:
        normalized_weights = weights_by_degree

    return local_influences, normalized_weights, total_influence


def estimate_total_influence(encoding, n_cities, problem, delta=0.01, seed=None):
    """
    Empirical-mean Monte-Carlo estimator of total influence I[f] for a
    REAL-VALUED function f : {-1,1}^n -> R  (O'Donnell Def 2.17 / 2.27).

    Identity (Thm 2.20 summed over i, averaged over i):
        E_{i ~ [n], x ~ cube}[ (D_i f(x))^2 ] = I[f] / n.

    Input:
        f  : callable on tuples in {1,-1}^num_qubit, real output

    Returns (I_hat, half_width, per_coordinate_estimates).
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
        ) ** 2  # in [0, L^2]
        inf_sum[i] += z
        inf_cnt[i] += 1

    total_influence = num_qubit * float(inf_sum.sum() / float(N))  # unbiased: n * E[Z]
    half_width = delta / 2
    local_influences = inf_sum / np.maximum(
        inf_cnt, 1.0
    )  # per-coordinate Inf_i estimates
    return local_influences, total_influence, half_width


# ==========================================
# Plotting Functions
# ==========================================


def plot_global_influence(df_global, columns, save_path):
    """Plots the total influence vs number of cities."""
    plt.figure(figsize=(8, 5))

    pivot_df = df_global.pivot(
        index="n_cities", columns="encoding", values=columns
    ).sort("n_cities")

    x = pivot_df["n_cities"].to_numpy()
    encodings = [col for col in pivot_df.columns if col != "n_cities"]

    for enc in encodings:
        plt.plot(x, pivot_df[enc].to_numpy(), marker="o", label=enc)

    plt.title(r"Average Global Influence vs $n$")
    plt.xlabel("Number of cities ($n$)")
    plt.ylabel("Total Influence")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(title="Encoding")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_grouped_bar(
    df, index_col, value_col, target_n, save_path, title, xlabel, ylabel, ylim=None
):
    """Generic function to plot grouped bar charts from Polars data."""
    plt.figure(figsize=(10, 5))

    df_filtered = df.filter(pl.col("n_cities") == target_n)
    pivot_df = (
        df_filtered.pivot(index=index_col, columns="encoding", values=value_col)
        .sort(index_col)
        .fill_null(0.0)
    )

    x = pivot_df[index_col].to_numpy()
    encodings = [col for col in pivot_df.columns if col != index_col]

    width = 0.8 / len(encodings)

    for idx, enc in enumerate(encodings):
        offset = (idx - len(encodings) / 2 + 0.5) * width
        y = pivot_df[enc].to_numpy()
        plt.bar(x + offset, y, width=width, label=enc, edgecolor="black", linewidth=0.5)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if ylim is not None:
        plt.ylim(ylim)
    plt.xticks(x, rotation=0)
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.legend(title="Encoding")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==========================================
# Main Execution
# ==========================================


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute influence stats of available TSP encodings."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--size", type=int, help="Generate a random instance of this specific size."
    )
    source.add_argument("--file", type=str, help="Path to a TSPLIB .tsp file.")
    source.add_argument(
        "--range-size", type=int, nargs=3, help="Range of sizes: start stop step."
    )

    parser.add_argument(
        "--num-instances", type=int, default=25, help="Number of random instances."
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Random seed for instance generation."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.file:
        raise NotImplementedError(
            "TSPLIB file loading is not yet supported in this script."
        )
    elif args.size:
        target_sizes = [args.size]
    else:
        target_sizes = list(np.arange(*args.range_size))

    n_instances = args.num_instances
    base_seed = args.seed
    max_size = max(target_sizes)

    global_records = []
    local_records = []
    spectral_records = []

    total_iterations = len(target_sizes) * n_instances * len(ENCODINGS)
    print(
        f"Computing for n_cities from {min(target_sizes)} to {max_size} ({n_instances} instances each)\n"
    )

    print(f"Set of encoding tested : {ENCODINGS.keys()}")

    with tqdm(total=total_iterations, desc="Analyzing encodings", unit="calc") as pbar:
        for n_cities in target_sizes:
            active_encoding = {}
            for k, v in ENCODINGS.items():
                if k == "group" or k == "truncated" or k == "random_tsp":
                    active_encoding[k] = v(n_cities)
                elif k == "one_hot":
                    if n_cities < 5:
                        active_encoding[k] = v()
                else:
                    active_encoding[k] = v()

            sum_total_inf_exact = {f"{name}_exact": 0.0 for name in active_encoding}
            sum_local_inf_exact = {
                f"{name}_exact": np.zeros(enc.num_qubits(n_cities))
                for name, enc in active_encoding.items()
            }
            sum_total_inf_estimated = {
                f"{name}_estimated": 0.0 for name in active_encoding
            }
            sum_local_inf_estimated = {
                f"{name}_estimated": np.zeros(enc.num_qubits(n_cities))
                for name, enc in active_encoding.items()
            }
            sum_total_inf = sum_total_inf_exact | sum_total_inf_estimated
            sum_local_inf = sum_local_inf_exact | sum_local_inf_estimated

            sum_weights = {
                f"{name}_exact": np.zeros(enc.num_qubits(n_cities) + 1)
                for name, enc in active_encoding.items()
            }

            for instance_idx in range(n_instances):
                current_seed = base_seed + instance_idx
                problem = TSPProblem.generate_instance(
                    n_cities=n_cities,
                    encoding=LehmerEncoding,
                    seed=current_seed,
                    min_coord=0,
                    max_coord=1,
                )

                for name, enc in active_encoding.items():
                    loc_inf, weights, tot_inf = compute_total_influence(
                        enc, n_cities, problem
                    )
                    loc_inf_estimated, tot_inf_estimated, half_width = (
                        estimate_total_influence(enc, n_cities, problem)
                    )
                    sum_total_inf[f"{name}_exact"] += tot_inf
                    sum_local_inf[f"{name}_exact"] += loc_inf
                    sum_total_inf_estimated[f"{name}_estimated"] += tot_inf_estimated
                    sum_local_inf_estimated[f"{name}_estimated"] += loc_inf_estimated
                    sum_weights[f"{name}_exact"] += weights
                    pbar.update(1)

            for name, enc in active_encoding.items():
                avg_total = sum_total_inf[f"{name}_exact"] / n_instances
                avg_local = sum_local_inf[f"{name}_exact"] / n_instances
                avg_weights = sum_weights[f"{name}_exact"] / n_instances

                global_records.append(
                    {
                        "encoding": f"{name}_exact",
                        "n_cities": n_cities,
                        "total_influence": avg_total,
                    }
                )

                for i, val in enumerate(avg_local):
                    local_records.append(
                        {
                            "encoding": f"{name}_exact",
                            "n_cities": n_cities,
                            "qubit_index": i,
                            "local_influence": val,
                        }
                    )

                for d, val in enumerate(avg_weights):
                    spectral_records.append(
                        {
                            "encoding": f"{name}_exact",
                            "n_cities": n_cities,
                            "degree": d,
                            "weight": val,
                        }
                    )

            for name, enc in active_encoding.items():
                avg_total = sum_total_inf[f"{name}_estimated"] / n_instances
                avg_local = sum_local_inf[f"{name}_estimated"] / n_instances

                global_records.append(
                    {
                        "encoding": f"{name}_estimated",
                        "n_cities": n_cities,
                        "total_influence": avg_total,
                    }
                )

                for i, val in enumerate(avg_local):
                    local_records.append(
                        {
                            "encoding": f"{name}_estimated",
                            "n_cities": n_cities,
                            "qubit_index": i,
                            "local_influence": val,
                        }
                    )

    os.makedirs("./data", exist_ok=True)
    os.makedirs("./img", exist_ok=True)

    df_global = pl.DataFrame(global_records)
    df_local = pl.DataFrame(local_records)
    df_spectral = pl.DataFrame(spectral_records)

    df_global.write_parquet("./data/influence_global.parquet")
    df_local.write_parquet("./data/influence_local.parquet")
    df_spectral.write_parquet("./data/influence_spectral.parquet")
    print("\nData successfully exported to ./data/ (*.parquet)")

    plot_global_influence(
        df_global, "total_influence", "./img/plot_global_influence.png"
    )
    plot_global_influence(
        df_global,
        "total_influence_estimated",
        "./img/plot_global_influence_estiated.png",
    )

    plot_grouped_bar(
        df=df_local,
        index_col="qubit_index",
        value_col="local_influence",
        target_n=max_size,
        save_path=f"./img/plot_local_influence_{max_size}cities.png",
        title=f"Average Local Influence ({max_size} cities)",
        xlabel="Bit Coordinate ($i$)",
        ylabel=r"Local Influence $I_i[f]$",
    )

    plot_grouped_bar(
        df=df_spectral,
        index_col="degree",
        value_col="weight",
        target_n=max_size,
        save_path=f"./img/plot_spectral_weights_{max_size}cities.png",
        title=f"Spectral Weight Distribution ({max_size} cities)",
        xlabel=r"Monomial Degree ($d = |S|$)",
        ylabel="Fraction of Variance",
        ylim=(0, 1.05),
    )

    plot_grouped_bar(
        df=df_local,
        index_col="qubit_index",
        value_col="local_influence_estimated",
        target_n=max_size,
        save_path=f"./img/plot_local_influence_estimated_{max_size}cities.png",
        title=f"Average Local Influence_estimated ({max_size} cities)",
        xlabel="Bit Coordinate ($i$)",
        ylabel=r"Local Influence $I_i[f]$",
    )

    print("Plots successfully saved to ./img/")
