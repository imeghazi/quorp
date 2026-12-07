"""
scripts/measure_decode_cost.py

Time of decoding + costing one sample, per encoding and size, measured
locally: the encoding-dependent part of a variational iteration's cost.
estimate_campaign_cost.py subtracts it from the pilot's Miller runs to get
the simulation cost per sample (a function of the qubits only), then adds
each encoding's own value back.

Measured as FVQE evaluates since the batched path: problem.costs_from_bits()
on batches of `--batch` uniformly random bit rows (the initial pi/2 state;
one FVQE iteration at m = 29 draws 37,400): vectorized decoding for the
encodings that have decode_batch (Miller, compiled with numba when the
"fast" extra is installed), row by row otherwise. --strings times the
former path instead, problem.costs() on bitstrings. The decode cache is
disabled (every sample decoded: the worst case, as for an upper bound).

    uv run python scripts/measure_decode_cost.py --out results/decode_cost.json
    uv run python scripts/measure_decode_cost.py --sizes 6 14 22 30 42 --encodings miller group
"""

import argparse
import json
import time

import numpy as np

from quantum_or_problems.problems.travelling_salesman.encodings import TSPEncoding
from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem

ENCODINGS = ["miller", "lehmer", "gray_trotter", "random", "group", "truncated_group"]


def seconds_per_sample(encoding: str, n: int, batch: int, batches: int, rng, strings: bool = False) -> float:
    """Median over batches of (cost time / batch rows), cache disabled."""
    enc = TSPEncoding.from_name(encoding, n)
    enc.decode_cache_size = 0
    problem = TSPProblem.load(size=n, seed=0, encoding=enc)
    q = problem.num_qubits
    problem.costs_from_bits(np.zeros((1, q), dtype=np.uint8))  # numba compilation
    times = []
    for _ in range(batches):
        bits = rng.integers(0, 2, size=(batch, q), dtype=np.uint8)
        if strings:
            bitstrings = ["".join(map(str, row)) for row in bits]
            t0 = time.perf_counter()
            problem.costs(bitstrings)
        else:
            t0 = time.perf_counter()
            problem.costs_from_bits(bits)
        times.append((time.perf_counter() - t0) / batch)
    return float(np.median(times))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Decoding + cost time per sample, per encoding and size.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[*range(4, 31, 2), 42])
    parser.add_argument("--encodings", nargs="+", default=ENCODINGS)
    parser.add_argument("--batch", type=int, default=20000, help="Rows per timed call.")
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--strings", action="store_true", help="Time the former per-bitstring path.")
    parser.add_argument("--out", default="results/decode_cost.json")
    args = parser.parse_args(argv)

    rng = np.random.default_rng(0)
    table = {}
    for encoding in args.encodings:
        table[encoding] = {}
        for n in args.sizes:
            s = seconds_per_sample(encoding, n, args.batch, args.batches, rng, args.strings)
            table[encoding][str(n)] = s
            print(f"{encoding:16s} m={n:3d}  {s * 1e6:8.1f} us/sample", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"batch": args.batch, "path": "strings" if args.strings else "bits", "seconds_per_sample": table}, f, indent=1)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
