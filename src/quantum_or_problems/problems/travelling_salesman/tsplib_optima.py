"""
quantum_or_problems/problems/travelling_salesman/tsplib_optima.py

Published optimal tour lengths of symmetric TSPLIB instances (TSPLIB,
Reinelt 1991; values as listed on the TSPLIB STSP page), with TSPLIB's own
distance conventions (nint EUC_2D, GEO, ATT, explicit matrices).

TSPProblem.load(file=...) uses them as the instance's known optimum when no
optimal tour (.opt.tour) is given, and checks them against the tour when one
is. tests/test_tsplib_optima.py checks every value that has a tour file, and
the others by ILP for the instances small enough.
"""

TSPLIB_OPTIMA: dict[str, int] = {
    "burma14": 3323,
    "ulysses16": 6859,
    "gr17": 2085,
    "gr21": 2707,
    "ulysses22": 7013,
    "gr24": 1272,
    "fri26": 937,
    "bayg29": 1610,
    "bays29": 2020,
    "dantzig42": 699,
    "swiss42": 1273,
    "att48": 10628,
    "gr48": 5046,
    "hk48": 11461,
    "eil51": 426,
    "berlin52": 7542,
    "brazil58": 25395,
    "st70": 675,
    "eil76": 538,
    "pr76": 108159,
    "gr96": 55209,
    "rat99": 1211,
    "kroA100": 21282,
    "kroB100": 22141,
    "kroC100": 20749,
    "kroD100": 21294,
    "kroE100": 22068,
    "rd100": 7910,
    "eil101": 629,
    "lin105": 14379,
    "ch130": 6110,
    "ch150": 6528,
    "a280": 2579,
}


def tsplib_optimum(name: str) -> int | None:
    """Published optimum of the TSPLIB instance `name` (file stem), or None."""
    return TSPLIB_OPTIMA.get(name)
