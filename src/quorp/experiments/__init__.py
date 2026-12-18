"""
quorp/experiments/

Experiment definitions for this repo: builders and computations registered
by name, plus runner selection. YAML specs (repo-root experiments/) refer to
them by name; the `quorp` CLI (quorp.cli) runs and submits them.

Add a new experiment: write a builder in a module here, decorate it with
@register_builder("name"), import the module below.
"""

from quorp.experiments import tsp  # noqa: F401  (registers builders)
from quorp.experiments.registry import (
    BUILDERS,
    COMPUTATIONS,
    Params,
    SpecError,
    build,
    builder_defaults,
    builder_split,
    get_builder,
    get_computation,
    register_builder,
    register_computation,
)
from quorp.experiments.runners import make_runner

__all__ = [
    "BUILDERS",
    "COMPUTATIONS",
    "Params",
    "SpecError",
    "build",
    "builder_defaults",
    "builder_split",
    "get_builder",
    "get_computation",
    "register_builder",
    "register_computation",
    "make_runner",
]
