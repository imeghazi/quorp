"""
Every encoding decodes exactly as the reference recorded in
data/decode_golden.json.gz (make_golden.py), for sizes 3..58: the
optimisations (caching, precomputation, batch decoding) must not change a
single tour.
"""

import gzip
import json
import os

import pytest

from quantum_or_problems.problems.travelling_salesman.encodings import TSPEncoding

with gzip.open(os.path.join(os.path.dirname(__file__), "data", "decode_golden.json.gz"), "rt") as _f:
    CASES = sorted(json.load(_f))


@pytest.mark.parametrize("case", CASES)
def test_decode_matches_reference(case, decode_golden):
    name, n = case.split("/")
    n = int(n)
    ref = decode_golden[case]
    enc = TSPEncoding.from_name(name, n)
    assert enc.num_qubits(n) == ref["num_qubits"]
    got = [enc.decode(b, n) for b in ref["bitstrings"]]
    got = [None if t is None else [int(c) for c in t] for t in got]
    assert got == ref["tours"]
    # Second pass: answers served from any cache are the same.
    again = [enc.decode(b, n) for b in ref["bitstrings"]]
    again = [None if t is None else [int(c) for c in t] for t in again]
    assert again == ref["tours"]


@pytest.mark.parametrize("case", [c for c in CASES if not c.startswith("one_hot")])
def test_decode_is_a_permutation(case, decode_golden):
    name, n = case.split("/")
    n = int(n)
    enc = TSPEncoding.from_name(name, n)
    for b in decode_golden[case]["bitstrings"][:20]:
        assert sorted(enc.decode(b, n)) == list(range(n))
