"""
scripts/compute_random_optima.py

Compute once the optimum of the random instances an experiment uses and
store it in the package cache (problems/travelling_salesman/data/
random_optima.json), so that experiments get c* from TSPProblem.load
(`optimum: null`) instead of solving an ILP in every SLURM task. Entries
already in the cache are skipped. Commit the updated JSON so the HPC
checkout has it.

    uv run python scripts/compute_random_optima.py --sizes 4 6 8 --instances 10
    uv run python scripts/compute_random_optima.py --sizes $(seq 4 2 30) --instances 10 --seed 0

Held-Karp (exact) up to --exact-max cities, the ILP (HiGHS, MTZ) above; a
run whose ILP is not proved optimal (time limit) is reported and not stored.
"""

import argparse
import time

from quantum_or_problems.problems.travelling_salesman import random_optima
from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--instances", type=int, required=True, help="Instances per size.")
    parser.add_argument("--seed", type=int, default=0, help="First instance seed (default 0).")
    parser.add_argument("--exact-max", type=int, default=12,
                        help="Held-Karp up to this size, ILP above (default 12).")
    parser.add_argument("--time-limit", type=float, default=None,
                        help="ILP time limit per instance, seconds (default: none).")
    args = parser.parse_args(argv)

    table = dict(random_optima._table())
    for n in args.sizes:
        for seed in range(args.seed, args.seed + args.instances):
            problem = TSPProblem.load(size=n, seed=seed)
            if problem.instance_id in table:
                continue
            t0 = time.time()
            if n <= args.exact_max:
                res, source = problem.solve_exactly(), "exact"
            else:
                kwargs = {"time_limit": args.time_limit} if args.time_limit else {}
                res, source = problem.solve_ilp(**kwargs), "ilp"
            if not res.get("is_optimal", False):
                print(f"{problem.instance_id}: not proved optimal ({source}), not stored")
                continue
            tour = [int(c) for c in res["tour"]]
            table[problem.instance_id] = {
                "tour": tour,
                "cost": float(problem.cost(tour)),
                "source": source,
            }
            print(f"{problem.instance_id}: {table[problem.instance_id]['cost']:.6f} "
                  f"({source}, {time.time() - t0:.1f}s)", flush=True)
            random_optima.save(table)  # save as we go: long ILPs can be interrupted


if __name__ == "__main__":
    main()
