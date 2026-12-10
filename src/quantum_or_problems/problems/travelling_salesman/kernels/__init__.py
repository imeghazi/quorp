"""
quantum_or_problems/problems/travelling_salesman/kernels

Compiled loops (numba, extra "fast"; travelling_salesman/_numba.py) of the
TSP: one module per encoding, plus the tour costs.

Every encoding module has the same entry point,

    decode(bits, n_cities, ...) -> (B, n_cities) int64 tours, 0-indexed

which replays the encoding's decode on every row of a (B, num_qubits)
uint8 bit array (contiguous), so row b is decode(bitstring b): checked
against decode in tests/test_batch_decode.py. The encodings call it from
their _decode_batch (TSPEncoding.decode_batch); the extra arguments are
the encoding's own tables.

    miller.py, miller94.py, miller96.py, lehmer.py, gray_trotter.py,
    random.py, truncated_group.py,
    group.py     one per encoding (one-hot has none)
    tour_costs.py   lengths of many tours (TSPProblem)
    _bigint.py      big integers as int64 arrays of 16-bit limbs (ranks
                    exceed 64 bits from 21 cities)
    _fenwick.py     k-th free slot in O(log n)
    _blake2b.py     hashlib.blake2b of one block (random encoding)
    _ranking.py     RankingFormat ranks and GroupUnranker (group encodings)

Numpy array operations over the rows were tried first: exact, but at most
~4x faster than decode (thousands of small array operations, integer
divisions); compiled loops are 5-25x faster.
"""
