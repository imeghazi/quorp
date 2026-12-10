"""
miller94 (Miller et al. 1994, Thm 6a) and miller96 (Miller et al. 1996,
corrected): one-to-one maps from bitstrings to tours, encode inverts
decode, and miller94 changes exactly two cities per bit flip.
"""

import itertools
import math
import random

import pytest

from quantum_or_problems.problems.travelling_salesman.encodings import TSPEncoding
from quantum_or_problems.problems.travelling_salesman.encodings import miller96 as m96


def _flip(bits: str, j: int) -> str:
    return bits[:j] + ("1" if bits[j] == "0" else "0") + bits[j + 1:]


def _cayley(a, b) -> int:
    """Fewest transpositions turning tour a into tour b."""
    where = {v: i for i, v in enumerate(b)}
    perm, seen, cycles = [where[v] for v in a], set(), 0
    for i in range(len(a)):
        if i not in seen:
            cycles += 1
            while i not in seen:
                seen.add(i)
                i = perm[i]
    return len(a) - cycles


@pytest.mark.parametrize("name", ["miller94", "miller96"])
def test_one_to_one_exhaustive(name):
    for n in range(2, 11):
        enc = TSPEncoding.from_name(name, n)
        q = enc.num_qubits(n)
        if q > 16:
            continue
        tours = set()
        for x in range(2**q):
            t = enc.decode(format(x, f"0{q}b"), n)
            assert sorted(t) == list(range(n))
            tours.add(tuple(t))
        assert len(tours) == 2**q, (n, len(tours))


@pytest.mark.parametrize("name", ["miller94", "miller96"])
def test_encode_inverts_decode(name):
    rng = random.Random(0)
    for n in [*range(2, 21), 24, 30, 42, 58]:
        enc = TSPEncoding.from_name(name, n)
        q = enc.num_qubits(n)
        for _ in range(20):
            bits = "".join(rng.choice("01") for _ in range(q))
            assert enc.encode(enc.decode(bits, n), n) == bits, (n, bits)


@pytest.mark.parametrize("name", ["miller94", "miller96"])
def test_encode_rejects_unreachable_tours(name):
    n = 6
    enc = TSPEncoding.from_name(name, n)
    image = {tuple(enc.decode(format(x, f"0{enc.num_qubits(n)}b"), n)) for x in range(2 ** enc.num_qubits(n))}
    outside = next(t for t in itertools.permutations(range(n)) if t not in image)
    with pytest.raises(ValueError):
        enc.encode(outside, n)


def test_miller94_bit_flip_is_one_transposition():
    rng = random.Random(1)
    for n in [*range(2, 13), 20, 42]:
        enc = TSPEncoding.from_name("miller94", n)
        q = enc.num_qubits(n)
        for _ in range(30):
            bits = "".join(rng.choice("01") for _ in range(q))
            t = enc.decode(bits, n)
            for j in range(q):
                u = enc.decode(_flip(bits, j), n)
                assert sum(a != b for a, b in zip(t, u)) == 2, (n, bits, j)


def test_miller94_num_qubits():
    # k_1 = 0, k_n = k_{n//2} + k_{ceil(n/2)} + n//2 (Theorem 6), k_{2^m} = m 2^(m-1)
    enc = TSPEncoding.from_name("miller94", 8)
    assert [enc.num_qubits(n) for n in range(2, 11)] == [1, 2, 4, 5, 7, 9, 12, 13, 15]
    for m in range(1, 7):
        assert enc.num_qubits(2**m) == m * 2 ** (m - 1)


def test_miller96_bounded_flips_and_size():
    rng = random.Random(2)
    for n in [8, 14, 30, 42]:
        enc = TSPEncoding.from_name("miller96", n)
        q = enc.num_qubits(n)
        assert q <= math.log2(math.factorial(n))
        for _ in range(20):
            bits = "".join(rng.choice("01") for _ in range(q))
            t = enc.decode(bits, n)
            assert max(_cayley(t, enc.decode(_flip(bits, j), n)) for j in range(q)) <= 12


def _code_vector_recursive(code, k, r):
    """[V; r, k] exactly as the paper's Step 3a recursion (r -> r + 1, k -> k + 1)."""
    if r == 1:
        (i1,) = code
        vec = [(m96.SMALL, m, 0) for m in range(k - 1)]
        if i1 == 0:
            return vec + [(m96.LARGE, 0, 0)]
        vec[i1 - 1] = (m96.LARGE, 0, i1)
        return vec + [(m96.SMALL, i1 - 1, 0)]
    z = _code_vector_recursive(code[:-1], k - 1, r - 1) + [(m96.LARGE, r - 1, 0)]
    if code[-1]:
        c = z.index((m96.SMALL, code[-1] - 1, 0))
        z[c] = (m96.LARGE, r - 1, code[-1])
        z[-1] = (m96.SMALL, code[-1] - 1, 0)
    return z


def test_miller96_code_vector_matches_paper_recursion():
    for k in range(2, 7):
        for r in range(1, k):
            for code in itertools.product(range(k - r + 1), repeat=r):
                assert m96.code_vector(code, k, r) == _code_vector_recursive(code, k, r)


def test_miller96_steps_are_one_to_one():
    """Every admissible small step: the k new cities' labels differ for different bits."""
    for k in range(2, 7):
        for p in range(1, 4):
            for r in range(1, k):
                if k * p + r > 16 or not m96.step_ok(10**6, k, p, r):
                    continue
                step = m96._Step(k, p, r, n=m96.thresholds(k, p)[r], start=0)
                seen = set()
                for x in range(2 ** step.num_bits):
                    f = tuple(step.suffix(step.values(format(x, f"0{step.num_bits}b"))))
                    assert len(set(f)) == k and max(f) <= step.n + k
                    seen.add(f)
                assert len(seen) == 2 ** step.num_bits, (k, p, r)
