"""
quorp/solvers/

One algorithm on one instance, compared with the exact optimum: the code
behind `quorp solve <solver>`.

    quorp solve tsp-fvqe  --size 6 --encoding miller
    quorp solve tsp-vqe   --size 6 --encoding miller --optimizer cobyla
    quorp solve tsp-ifvqe --size 8 --rounds 5
    quorp solve tsp-qaoa  --size 4 --p 2
    quorp solve vc        --path 4 --runner numpy
    quorp solve cvrptw    --optimum exact

Each solver module has DESCRIPTION, add_args(parser) and run(args). Add a
solver: write such a module and list it in SOLVERS. Its modules import
quantum_or_lib algorithms at load time, so they are imported on demand.
"""

import argparse
import importlib

# solver name -> module (under quorp.solvers)
SOLVERS = {
    "tsp-fvqe": "tsp_fvqe",
    "tsp-vqe": "tsp_vqe",
    "tsp-ifvqe": "tsp_ifvqe",
    "tsp-qaoa": "tsp_qaoa",
    "vc": "vc",
    "cvrptw": "cvrptw",
}


def get_solver(name: str):
    """The solver module registered as `name`."""
    if name not in SOLVERS:
        raise ValueError(f"Unknown solver {name!r}. Available: {', '.join(SOLVERS)}")
    return importlib.import_module(f"quorp.solvers.{SOLVERS[name]}")


def main(name: str, argv=None, prog: str | None = None) -> None:
    """Parse argv (default: sys.argv[1:]) with the solver's options and run it."""
    solver = get_solver(name)
    parser = argparse.ArgumentParser(prog=prog, description=solver.DESCRIPTION)
    solver.add_args(parser)
    solver.run(parser.parse_args(argv))
