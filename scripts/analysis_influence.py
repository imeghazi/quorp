"""CLI entry point. All logic lives in analysis/influence.py and
graphics/plots.py — this file only parses args and orchestrates."""

import argparse

import numpy as np

from quantum_or_problems.analysis.influence import run_influence_study
from quantum_or_problems.problems.travelling_salesman.encodings import (
    LehmerEncoding,
    MillerEncoding,
    TruncatedGroupEncoding,
)
from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem

ENCODINGS = {
    "lehmer": LehmerEncoding,
    "miller": MillerEncoding,
    "truncated": TruncatedGroupEncoding,
}


def problem_generator(n_cities, seed):
    return TSPProblem.generate_instance(
        n_cities=n_cities, encoding=LehmerEncoding, seed=seed, min_coord=0, max_coord=1
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute influence stats of TSP encodings."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--size", type=int)
    source.add_argument("--file", type=str)
    source.add_argument("--range-size", type=int, nargs=3)
    parser.add_argument("--num-instances", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.file:
        raise NotImplementedError("TSPLIB file loading is not yet supported.")
    target_sizes = [args.size] if args.size else list(np.arange(*args.range_size))

    results = run_influence_study(
        ENCODINGS,
        target_sizes,
        problem_generator,
        n_instances=args.num_instances,
        base_seed=args.seed,
    )
    results.write_parquet("./data")


if __name__ == "__main__":
    main()
