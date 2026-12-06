"""
Seeded FVQE and IterativeFVQE runs reproduce data/e2e_golden.json.gz
(make_e2e_golden.py): same histories, parameters, best bitstring and tour.
Speed-ups must not change a run.
"""

import importlib.util
import os

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "make_e2e_golden", os.path.join(os.path.dirname(__file__), "data", "make_e2e_golden.py")
)
_gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gen)

CASES = [
    f"{algo}/{enc}/{n}"
    for algo in ["fvqe", "ifvqe"]
    for enc in _gen.ENCODINGS
    for n in _gen.SIZES
]


@pytest.mark.parametrize("case", CASES)
def test_run_matches_reference(case, e2e_golden):
    algo, enc, n = case.split("/")
    got = _gen.run_case(algo, enc, int(n))
    ref = e2e_golden[case]
    for key in ("energy_history", "best_cost_history", "final_params"):
        np.testing.assert_allclose(got[key], ref[key], rtol=1e-12, atol=1e-12, err_msg=key)
    for key in ("n_circuit_executions_history", "final_best_bitstring", "tour"):
        assert got[key] == ref[key], key
    assert got["final_best_cost"] == pytest.approx(ref["final_best_cost"], rel=1e-12)
