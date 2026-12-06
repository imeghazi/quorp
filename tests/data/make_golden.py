"""
Regenerate the reference decodes used by tests/test_encodings_regression.py.

Run ONLY on code whose behaviour is the reference (it records what the
encodings return today); the tests then check later versions against it:

    python tests/data/make_golden.py
"""

import gzip
import json
import os

import numpy as np

from quantum_or_problems.problems.travelling_salesman.encodings import TSPEncoding

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "decode_golden.json.gz")

SIZES = {
    "lehmer": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 29, 42, 52, 58],
    "gray_trotter": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 29, 42, 52, 58],
    "random": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 29, 42, 52, 58],
    "miller": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 29, 42, 52, 58],
    "truncated_group": [4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 29, 42, 52, 58],
    "group": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 29, 42, 52, 58],
    "one_hot": [3, 4, 5],
}
N_RANDOM = 150


def bitstrings(q, rng):
    edge = ["0" * q, "1" * q, ("01" * q)[:q], ("10" * q)[:q]]
    rand = ["".join(map(str, rng.integers(0, 2, q))) for _ in range(N_RANDOM)]
    if q <= 8:  # small: every bitstring
        rand = [format(i, f"0{q}b") for i in range(2**q)]
    return edge + rand


def main():
    rng = np.random.default_rng(12345)
    data = {}
    for name, sizes in SIZES.items():
        for n in sizes:
            enc = TSPEncoding.from_name(name, n)
            q = enc.num_qubits(n)
            bs = bitstrings(q, rng)
            tours = [enc.decode(b, n) for b in bs]
            tours = [None if t is None else [int(c) for c in t] for t in tours]
            data[f"{name}/{n}"] = {"num_qubits": q, "bitstrings": bs, "tours": tours}
            print(name, n, q, flush=True)
    with gzip.open(OUT, "wt") as f:
        json.dump(data, f)


if __name__ == "__main__":
    main()
