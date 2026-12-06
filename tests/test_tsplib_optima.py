"""The published TSPLIB optima (tsplib_optima.py) match our distances."""

import os

import pytest

from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem
from quantum_or_problems.problems.travelling_salesman.tsplib_optima import TSPLIB_OPTIMA

TSPLIB = os.path.join(os.path.dirname(__file__), "..", "instances", "tsplib")
WITH_TOUR = [
    n for n in TSPLIB_OPTIMA
    if os.path.exists(os.path.join(TSPLIB, f"{n}.tsp"))
    and os.path.exists(os.path.join(TSPLIB, f"{n}.opt.tour"))
]


@pytest.mark.parametrize("name", WITH_TOUR)
def test_published_optimum_is_the_tour_cost(name):
    p = TSPProblem.load(
        file=os.path.join(TSPLIB, f"{name}.tsp"),
        opt_file=os.path.join(TSPLIB, f"{name}.opt.tour"),
        encoding="lehmer",
    )
    assert p.known_optimum["cost"] == pytest.approx(TSPLIB_OPTIMA[name])


def test_table_is_the_known_optimum_without_tour():
    p = TSPProblem.load(file=os.path.join(TSPLIB, "burma14.tsp"), encoding="lehmer")
    assert p.known_optimum["cost"] == 3323
    assert p.known_optimum["solution"] is None
    assert p.known_optimum["source"] == "TSPLIB published optimum"


@pytest.mark.parametrize("name", ["burma14", "gr17", "gr21"])
def test_published_optimum_by_ilp(name):
    pytest.importorskip("pyomo")
    p = TSPProblem.load(file=os.path.join(TSPLIB, f"{name}.tsp"), encoding="lehmer")
    try:
        r = p.solve_ilp()
    except Exception as e:  # no MILP solver installed
        pytest.skip(f"ILP unavailable: {e}")
    assert r["cost"] == pytest.approx(TSPLIB_OPTIMA[name])
