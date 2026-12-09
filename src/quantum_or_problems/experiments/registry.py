"""
quantum_or_problems/experiments/registry.py

Name -> callable registries used by experiment specs (YAML).

    builder:      callable(params: Params) -> dict of Experiment kwargs
                  (algorithms, problem_factory / problems / problem,
                  instance_params, n_runs_per_instance, optimum, metrics...).
                  Runner, output and computations are added by the launcher.
    computation:  callable(params: dict, **opts) -> callable(ctx)
                  i.e. a factory returning the computation the Experiment
                  will call (see quantum_or_lib.experiments.computations).

Builders read params with p["key"] (required: a missing or empty value is
reported as a SpecError) or p.get("key", default) (optional); defaults
declared in register_builder() fill the rest.

Register with the decorators; modules defining builders are imported by
quantum_or_problems.experiments so that their registrations run.
"""

from collections.abc import Callable, Mapping


class SpecError(ValueError):
    """
    An experiment spec is invalid (unknown key, builder, runner, encoding,
    missing value...). The CLI prints it without a traceback.
    """


BUILDERS: dict[str, Callable] = {}
BUILDER_DEFAULTS: dict[str, dict] = {}
BUILDER_SPLITS: dict[str, tuple[Callable, tuple]] = {}
COMPUTATIONS: dict[str, Callable] = {}


class Params(dict):
    """
    Builder params: a dict whose missing (or empty, e.g. `iters:` in YAML)
    keys raise SpecError naming the builder and the param, instead of a
    KeyError / TypeError deep inside the builder.
    """

    def __init__(self, builder: str, values: Mapping):
        super().__init__(values)
        self.builder = builder

    def __getitem__(self, key):
        value = self.get(key)
        if value is None:
            state = "is empty" if key in self else "is missing"
            raise SpecError(
                f"Builder {self.builder!r} needs param {key!r}, which {state}. "
                f"Set it in the spec's params or with --set {key}=..."
            )
        return value


def register_builder(
    name: str,
    defaults: dict | None = None,
    split: Callable | None = None,
    split_name_keys: tuple = (),
):
    """
    Register an experiment builder under `name`.

    Args:
        name:     name used by specs (`builder: name`).
        defaults: param values used when neither the spec nor --set gives
                  one. Merged into the resolved params, so they are recorded
                  in the experiment manifest.
        split:    optional split(params, user_keys) -> list of param updates,
                  or None. Lets one grid point become several experiments,
                  e.g. a folder of instance files -> one experiment per
                  instance size. `user_keys` are the params the user gave
                  (spec, grid, overrides, --set), as opposed to defaults.
        split_name_keys: params set by `split` shown in the folder name
                  (e.g. ("size",)).
    """

    def deco(fn):
        if name in BUILDERS:
            raise ValueError(f"Builder {name!r} already registered.")
        BUILDERS[name] = fn
        BUILDER_DEFAULTS[name] = dict(defaults or {})
        if split is not None:
            BUILDER_SPLITS[name] = (split, tuple(split_name_keys))
        return fn

    return deco


def builder_split(name: str) -> tuple[Callable | None, tuple]:
    """(split function, name keys) of builder `name`, or (None, ())."""
    get_builder(name)
    return BUILDER_SPLITS.get(name, (None, ()))


def register_computation(name: str):
    """Register a computation factory under `name`."""

    def deco(fn):
        if name in COMPUTATIONS:
            raise ValueError(f"Computation {name!r} already registered.")
        COMPUTATIONS[name] = fn
        return fn

    return deco


def get_builder(name: str) -> Callable:
    """Registered builder `name`; SpecError if unknown."""
    try:
        return BUILDERS[name]
    except KeyError:
        raise SpecError(
            f"Unknown builder {name!r}. Available: {sorted(BUILDERS)}"
        ) from None


def builder_defaults(name: str) -> dict:
    """Default params of builder `name` (a copy); SpecError if unknown."""
    get_builder(name)
    return dict(BUILDER_DEFAULTS.get(name, {}))


def build(name: str, params: Mapping) -> dict:
    """
    Call builder `name` on `params` completed by its defaults.

    Returns:
        The builder's Experiment kwargs.
    """
    fn = get_builder(name)
    return fn(Params(name, {**BUILDER_DEFAULTS.get(name, {}), **params}))


def get_computation(name: str) -> Callable:
    """Registered computation `name`; SpecError if unknown."""
    try:
        return COMPUTATIONS[name]
    except KeyError:
        raise SpecError(
            f"Unknown computation {name!r}. Available: {sorted(COMPUTATIONS)}"
        ) from None
