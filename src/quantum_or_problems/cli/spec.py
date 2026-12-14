"""
quantum_or_problems/cli/spec.py

Experiment spec (YAML) loading and expansion.

A spec:

    name: tsp_ifvqe                  # readable prefix of the output folder name
    name_keys: [size]                # params shown in the folder name (default: grid keys)
    builder: tsp_ifvqe               # registered builder
    runner: numpy                    # or {name: aer_mps, max_memory_mb: 4096}
    output: {dir: results, format: parquet, level: compact}
    grid:                            # cartesian product -> one experiment per point
      size: [22, 24]
    params: {...}                    # passed to the builder (grid values merged in)
    overrides:                       # conditional params, applied after the grid
      - when: {size: 24}
        set: {instances: 10}
    computations:                    # {name: opts} or [name, ...]
      influence: {max_memory_mb: 1024}
    slurm: {time: "24:00:00", cpus: 1, mem: 16G, shards: instances}

`expand()` turns a spec into a list of *resolved points*: the same structure
without `grid` / `overrides`, with final params and `name_params` (the values
of name_keys). A resolved point is what gets stored in the experiment's
manifest (<experiment>.yaml, under extra.spec), so it can be re-run as is.

A builder may split a point further (register_builder(split=...)): e.g. a
folder of TSPLIB files becomes one experiment per instance size, exactly
like a `size` grid of random instances.

The output folder name is not written by hand: the Experiment builds it from
its parts (quantum_or_lib.io.experiment_label) as
`{name}_{algorithm classes}_{key}{value}...`, under `{output.dir}/{run_tag}/`,
e.g. results/20261204-153012/tsp_ifvqe_FVQE+IterativeFVQE_size8/.
"""

import copy
import difflib
import itertools
import os
import sys

import yaml
from quantum_or_lib.io import experiment_label

from quantum_or_problems.experiments import SpecError, builder_defaults, builder_split

TOP_LEVEL_KEYS = {
    "name",
    "name_keys",
    "builder",
    "runner",
    "output",
    "grid",
    "params",
    "overrides",
    "computations",
    "slurm",
}

DEFAULT_OUTPUT = {"dir": "results", "format": "parquet", "level": "compact"}

# Top-level keys that --set assigns directly (not params / grid axes).
_SPEC_SCALARS = ("runner", "name", "name_keys", "builder")


def load_spec(path: str) -> dict:
    """
    Load a spec file, or the resolved spec stored in an experiment manifest.

    Args:
        path: experiment spec YAML, or the manifest (<experiment>.yaml, or a
              legacy metadata.yaml) written by a run.

    Returns:
        The spec dict.
    """
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if "extra" in data and "lib" in data:  # an experiment manifest
        point = (data.get("extra") or {}).get("spec")
        if not point:
            raise SpecError(f"{path} is a manifest without a stored spec.")
        return point_to_spec(point)
    if "name_template" in data:
        raise SpecError(
            f"{path}: 'name_template' is no longer supported. The output folder "
            "name is built from `name`, the algorithm classes and the params "
            "listed in `name_keys` (default: the grid keys)."
        )
    unknown = set(data) - TOP_LEVEL_KEYS
    if unknown:
        raise SpecError(f"Unknown key(s) in {path}: {sorted(unknown)}")
    for key in ("name", "builder"):
        if key not in data:
            raise SpecError(f"{path}: missing required key {key!r}.")
    return data


def parse_sets(items: list[str] | None) -> dict:
    """
    Parse `--set key=value` items. Values are YAML-typed (8 -> int,
    [a, b] -> list, true -> bool). Dotted keys address nested sections,
    e.g. slurm.mem=32G or output.dir=/scratch/results.
    """
    out = {}
    for item in items or []:
        if "=" not in item:
            raise SpecError(f"--set expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        out[key.strip()] = yaml.safe_load(raw)
    return out


def _apply_set(spec: dict, key: str, value) -> None:
    """Apply one --set to a spec (grid axes and params are both addressable)."""
    if "." in key:
        section, sub = key.split(".", 1)
        spec.setdefault(section, {})
        if not isinstance(spec[section], dict):
            spec[section] = {"name": spec[section]} if section == "runner" else {}
        spec[section][sub] = value
        return
    if key in _SPEC_SCALARS:
        spec[key] = value
        return
    grid = spec.setdefault("grid", {}) or {}
    spec["grid"] = grid
    if key in grid and isinstance(value, list):
        grid[key] = value  # narrow/replace a grid axis: --set size=[22,24]
        return
    # A params key (or a grid axis pinned to one value).
    grid.pop(key, None)
    spec.setdefault("params", {})[key] = value


def _check_param_names(spec: dict, param_sets: set) -> None:
    """
    SpecError for a param the builder does not declare (in params, grid,
    an override's when / set, or --set): builders read only declared
    params, so a misspelled one (e.g. `rencenters`) would be silently
    ignored and the run would use the default.
    """
    known = set(builder_defaults(spec["builder"]))
    where = {}
    for k in spec.get("params") or {}:
        where.setdefault(k, "params")
    for k in spec.get("grid") or {}:
        where.setdefault(k, "grid")
    for i, rule in enumerate(spec.get("overrides") or []):
        for part in ("when", "set"):
            for k in rule.get(part) or {}:
                where.setdefault(k, f"overrides[{i}].{part}")
    for k in param_sets:
        where.setdefault(k, "--set")
    unknown = sorted(k for k in where if k not in known)
    if not unknown:
        return
    lines = []
    for k in unknown:
        close = difflib.get_close_matches(k, known, n=1)
        hint = f" (did you mean {close[0]!r}?)" if close else ""
        lines.append(f"  {k!r} in {where[k]}{hint}")
    raise SpecError(
        f"Spec {spec['name']!r}: unknown param(s) for builder {spec['builder']!r}:\n"
        + "\n".join(lines)
        + f"\nKnown params: {sorted(known)} (see `qor list`)."
    )


def _matches(when: dict, params: dict) -> bool:
    for k, cond in when.items():
        v = params.get(k)
        if isinstance(v, list):
            # An override applies to a whole point; a list param (e.g.
            # encodings) is only split into algorithm configs later by the
            # builder, so `when` cannot select one of its elements.
            raise SpecError(
                f"Override `when: {{{k}: {cond}}}`: {k!r} is a list param "
                f"({v}), expanded by the builder after the overrides, so an "
                "override cannot select some of its values. Use a separate "
                "spec for those values instead."
            )
        if isinstance(cond, list):
            if v not in cond:
                return False
        elif v != cond:
            return False
    return True


def point_label(point: dict) -> str:
    """
    Readable label of a point before its Experiment is built: spec name and
    name_params (no algorithm classes). Used for SLURM job names and logs.
    """
    return experiment_label(point["name"], (), point.get("name_params"))


def expand(spec: dict, sets: dict | None = None) -> list[dict]:
    """
    Expand a spec into resolved points (one per grid combination).

    Precedence (last wins): builder defaults < params < grid value < matching overrides < --set.

    Args:
        spec: spec dict from load_spec.
        sets: parsed --set values.

    Returns:
        List of resolved point dicts.
    """
    spec = copy.deepcopy(spec)
    sets = sets or {}
    # Default name keys: the spec's grid axes, including any that --set
    # pins to a single value (they still tell points apart).
    default_name_keys = list(spec.get("grid") or {})
    for key, value in sets.items():
        _apply_set(spec, key, value)

    grid = spec.get("grid") or {}
    grid = {k: (v if isinstance(v, list) else [v]) for k, v in grid.items()}
    grid_keys = list(grid)
    param_sets = {
        k for k in sets
        if "." not in k
        and k not in _SPEC_SCALARS
        and k not in grid_keys
    }

    name_keys = spec.get("name_keys")
    name_keys = default_name_keys if name_keys is None else list(name_keys)
    split, split_name_keys = builder_split(spec["builder"])

    _check_param_names(spec, param_sets)
    overrides = spec.get("overrides") or []
    matched = [False] * len(overrides)

    def resolve(base: dict, fixed: dict, final: bool = True) -> dict:
        """base + fixed (split values), then overrides, then --set."""
        params = {**copy.deepcopy(base), **fixed}
        for i, rule in enumerate(overrides):
            if _matches(rule.get("when", {}), params):
                params.update(copy.deepcopy(rule.get("set", {})))
                matched[i] |= final
        for k in param_sets:  # --set beats overrides (but not split values)
            if k not in fixed:
                params[k] = sets[k]
        return params

    resolved = []
    for combo in itertools.product(*grid.values()) if grid else [()]:
        base = builder_defaults(spec["builder"])
        base.update(copy.deepcopy(spec.get("params") or {}))
        base.update(dict(zip(grid_keys, combo)))
        if split is None:
            resolved.append((resolve(base, {}), name_keys))
            continue
        # Split on the params as the user sees them (overrides and --set
        # applied); user_keys tells given values from builder defaults.
        user_keys = set(spec.get("params") or {}) | set(grid_keys) | param_sets
        for rule in spec.get("overrides") or []:
            user_keys |= set(rule.get("set") or {})
        parts = split(resolve(base, {}, final=False), user_keys)
        if parts is None:
            resolved.append((resolve(base, {}), name_keys))
            continue
        keys = name_keys + [k for k in split_name_keys if k not in name_keys]
        resolved.extend((resolve(base, part), keys) for part in parts)

    # Not an error: --set can narrow the grid past an override (size=[14]).
    for rule, hit in zip(overrides, matched):
        if not hit:
            print(
                f"Warning: spec {spec['name']!r}: override `when: {rule.get('when')}` "
                "matches no point; its `set` is never applied.",
                file=sys.stderr,
            )

    points = []
    for params, name_keys in resolved:
        missing = [k for k in name_keys if k not in params]
        if missing:
            raise SpecError(
                f"name_keys {missing} are not params of spec {spec['name']!r}."
            )

        computations = spec.get("computations") or {}
        if isinstance(computations, list):
            computations = {name: {} for name in computations}

        points.append(
            {
                "name": spec["name"],
                "name_params": {k: params[k] for k in name_keys},
                "builder": spec["builder"],
                "runner": spec.get("runner", "numpy"),
                "output": {**DEFAULT_OUTPUT, **(spec.get("output") or {})},
                "params": params,
                "computations": {k: dict(v or {}) for k, v in computations.items()},
                "slurm": dict(spec.get("slurm") or {}),
            }
        )
    return points


def point_to_spec(point: dict) -> dict:
    """A resolved point as a grid-less spec that expands back to itself."""
    spec = {
        k: copy.deepcopy(v)
        for k, v in point.items()
        if k not in ("name_params", "experiment_name")  # experiment_name: legacy
    }
    spec["name_keys"] = list(point.get("name_params") or {})
    return spec


def dump_point(point: dict, path: str) -> str:
    """Write a resolved point as a standalone spec file (re-runnable)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(point_to_spec(point), f, sort_keys=False)
    return path
