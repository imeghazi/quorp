"""
scripts/analysis_influence.py

Fourier-analytic influence study of TSP encodings over random instances
(exact and estimated influence, per encoding and size). Needs the
`influence` extra (pyfwht).

Usage:
    python scripts/analysis_influence.py --size 6 --num-instances 10
    python scripts/analysis_influence.py --range-size 4 9 1 --encodings lehmer miller --out data/influence

Results: influence_{global,local,spectral}.parquet in --out.
"""

import argparse

from quantum_or_problems.analysis.influence import run_influence_study
from quantum_or_problems.problems.travelling_salesman.encodings import TSPEncoding
from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem


def problem_generator(n_cities, seed):
    """Same random instances as the experiments (seed i = instance i)."""
    return TSPProblem.load(size=n_cities, seed=seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Influence study of TSP encodings.")
    sizes = parser.add_mutually_exclusive_group(required=True)
    sizes.add_argument("--size", type=int, help="One instance size.")
    sizes.add_argument("--range-size", type=int, nargs=3, metavar=("START", "STOP", "STEP"),
                       help="Sizes range(START, STOP, STEP).")
    parser.add_argument("--encodings", nargs="+", default=["lehmer", "miller", "truncated_group"],
                        choices=TSPEncoding.available())
    parser.add_argument("--num-instances", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0, help="Seed of the first instance.")
    parser.add_argument("--out", default="data/influence", help="Output directory.")
    parser.add_argument("--max-memory-mb", type=int, default=1024,
                        help="Refuse exact influence above this memory (MB).")
    parser.add_argument("--max-qubits", type=int, default=24,
                        help="Skip an encoding at sizes where it needs more qubits.")
    return parser.parse_args()


def main():
    args = parse_args()
    sizes = [args.size] if args.size else list(range(*args.range_size))
    results = run_influence_study(
        args.encodings,
        sizes,
        problem_generator,
        n_instances=args.num_instances,
        base_seed=args.seed,
        max_memory_mb=args.max_memory_mb,
        max_qubits=args.max_qubits,
    )
    results.write_parquet(args.out)
    print(f"Results written to {args.out}/")


if __name__ == "__main__":
    main()
