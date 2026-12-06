"""
quantum_or_problems/experiments/tsp.py

TSP experiment builders and computations, referenced by name from YAML specs
(see experiments/*.yaml at the repo root).
"""

from functools import partial

from quantum_or_lib.algorithms import FVQE, QAOA
from quantum_or_lib.experiments import MetricsConfig, sweep

from quantum_or_problems.experiments.registry import (
    SpecError,
    register_builder,
    register_computation,
)
from quantum_or_problems.problems.travelling_salesman.encodings import (
    LehmerEncoding,
    OneHotEncoding,
    TSPEncoding,
)
from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem

DEFAULT_METRICS = dict(
    num_circuit_executions=True,
    optimal_cost=True,
    final_params=True,
    final_counts=True,
    energy_history=True,
    best_cost_history=True,
    counts_history=False,
)


def make_encodings(names: list[str] | str, n_cities: int) -> dict:
    """
    {encoding.name: encoding} for spec names (see TSPEncoding.available()).

    Keyed by the encoding's canonical name (spec alias "graytrotter" gives
    "gray_trotter"), so algorithm labels ("FVQE-gray_trotter") match
    encoding.name everywhere, e.g. in the locality analysis.
    """
    if isinstance(names, str):  # `--set encodings=lehmer`
        names = [names]
    try:
        encodings = [TSPEncoding.from_name(name, n_cities) for name in names]
    except ValueError as exc:
        raise SpecError(str(exc)) from None
    return {enc.name: enc for enc in encodings}


def _wrap_with(encoding):
    """problem_wrapper: re-encode a generated instance with `encoding`."""
    return lambda p: p.with_encoding(encoding)


def _instance_files(p) -> list[str]:
    """The instance files of `file` (a file, folder, pattern or list)."""
    try:
        return TSPProblem.instance_files(p["file"])
    except FileNotFoundError as exc:
        raise SpecError(str(exc)) from None


def _n_cities(p) -> int:
    """Number of cities: of the instance files if given, else `size`."""
    if not p.get("file"):
        return p["size"]
    sizes = sorted({TSPProblem.file_size(f) for f in _instance_files(p)})
    if len(sizes) > 1:
        raise SpecError(
            f"The instance files have sizes {sizes}: one experiment holds one "
            "size. `qor` splits a file list by size; from Python, give the "
            "files of one size."
        )
    return sizes[0]


def _opt_file(p, path: str) -> str | None:
    """Known optimal tour of instance `path`: opt_file auto / a path / null."""
    opt = p.get("opt_file")
    return TSPProblem.opt_file_for(path) if opt == "auto" else opt


def split_by_size(p, user_keys) -> list[dict] | None:
    """
    qor split (see register_builder): instance files -> one experiment per
    number of cities, like a `size` grid of random instances. Each part sets
    size, file (the files of that size) and instances (their count, so
    `slurm.shards: instances` gives one task per file). A `size` given by the
    user (grid, params, --set; not the builder default) keeps those sizes only.
    """
    if not p.get("file"):
        return None
    by_size = {}
    for path in _instance_files(p):
        by_size.setdefault(TSPProblem.file_size(path), []).append(path)
    if "size" in user_keys and p.get("size") is not None:
        wanted = p["size"] if isinstance(p["size"], list) else [p["size"]]
        by_size = {n: files for n, files in by_size.items() if n in wanted}
        if not by_size:
            raise SpecError(f"No instance file of size {wanted} in {p['file']!r}.")
    return [
        {"size": n, "file": files, "instances": len(files)}
        for n, files in sorted(by_size.items())
    ]


def _instances(p, encoding=None) -> dict:
    """
    Instance source + bookkeeping kwargs shared by the TSP builders.

    params: file (TSPLIB/JSON instance files of one size: a file, folder,
            pattern or list; `qor` splits them by size, see split_by_size)
            + opt_file (auto: x.opt.tour next to each x.tsp; or the path of
            the optimal tour of a single file), or size + instances + seed
            (random instances seeded seed, seed+1, ...); runs, optimum,
            metrics, run_seed (base seed of the runs, see
            Experiment.run_seed; null: unseeded).

    optimum: null (default: nothing computed, only a known optimum is
    recorded: the tour of opt_file, else the published TSPLIB optimum of
    the file, see tsplib_optima), "exact" (Held-Karp) or "ilp". Computing it can be
    extremely long. Legacy specs: include_ilp: true means optimum: ilp.
    """
    encoding = encoding or OneHotEncoding()
    optimum = p.get("optimum") or ("ilp" if p.get("include_ilp") else None)
    if optimum not in (None, "exact", "ilp"):
        raise SpecError(f"optimum must be exact, ilp or null, got {optimum!r}.")
    if p.get("opt_file") and not p.get("file"):
        raise SpecError("opt_file needs file (the instance it is the optimum of).")
    files = _instance_files(p) if p.get("file") else []
    if p.get("opt_file") not in (None, "auto") and len(files) > 1:
        raise SpecError("With several instance files, use opt_file: auto.")
    common = dict(
        n_runs_per_instance=p["runs"],
        run_seed=p.get("run_seed"),
        optimum=optimum,
        metrics=MetricsConfig(**{**DEFAULT_METRICS, **(p.get("metrics") or {})}),
    )
    if files:
        _n_cities(p)  # one size per experiment
        problems = [
            TSPProblem.load(file=path, opt_file=_opt_file(p, path), encoding=encoding)
            for path in files
        ]
        return dict(problems=problems, **common)

    size, first_seed = p["size"], p["seed"]
    return dict(
        problem_factory=lambda seed: TSPProblem.load(
            size=size, seed=seed, encoding=encoding
        ),
        instance_params=[{"seed": first_seed + i} for i in range(p["instances"])],
        **common,
    )


# Params every TSP builder understands (see _instances).
_INSTANCE_DEFAULTS = dict(
    size=6, seed=0, instances=1, runs=1, file=None, opt_file=None, optimum=None,
    run_seed=0,
)
# tau: FVQE filter order (null: the problem's default, 1 for the TSP).
_FVQE_DEFAULTS = dict(iters=100, shots=100, p_layers=1, encodings=["lehmer"], tau=None)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


@register_builder(
    "tsp_fvqe_encodings",
    split=split_by_size,
    split_name_keys=("size",),
    defaults={**_INSTANCE_DEFAULTS, **_FVQE_DEFAULTS},
)
def build_fvqe_encodings(p) -> dict:
    """
    FVQE on TSP, one algorithm config per encoding.

    params: size/seed/instances or file, runs, iters, shots, encodings, p_layers, tau
    """
    algorithms = sweep(
        cls=FVQE,
        axes={"encoding": make_encodings(p["encodings"], _n_cities(p))},
        problem_wrapper_factory=_wrap_with,
        base_run_kwargs={
            "p": p["p_layers"],
            "max_eval": p["iters"],
            "num_shots": p["shots"],
            "tau": p.get("tau"),
        },
    )
    return dict(algorithms=algorithms, **_instances(p, OneHotEncoding()))


@register_builder(
    "tsp_ifvqe_encodings",
    split=split_by_size,
    split_name_keys=("size",),
    defaults={
        **_INSTANCE_DEFAULTS,
        **_FVQE_DEFAULTS,
        "rounds": 5,
        "tol": None,
        "patience": 10,
        "min_iterations": 0,
        "plateau": "energy",
        "round_patience": None,
        "max_total_iters": None,
        "baseline_encodings": ["lehmer"],
        "round_improvement_base": "best_sol",
    },
)
def build_ifvqe_encodings(p) -> dict:
    """
    IterativeFVQE (FVQE + 2-opt rounds) across encodings, against FVQE.

    params: size/seed/instances or file, runs, iters, shots, rounds, tol,
            patience, min_iterations, plateau (energy|best), tau, encodings,
            baseline_encodings (empty: no baseline), p_layers,
            round_improvement_base, and the opt-in IterativeFVQE stops
            round_patience and max_total_iters (null: disabled)
    """
    from quantum_or_problems.problems.travelling_salesman.algorithms.iterative_fvqe import (
        IterativeFVQE,
    )

    n = _n_cities(p)
    run_kwargs = {
        "p": p["p_layers"],
        "max_eval": p["iters"],
        "num_shots": p["shots"],
        "tau": p.get("tau"),
        "tol": p.get("tol"),
        "patience": p["patience"],
        # Defaults are left out (None is dropped by sweep) so that config_ids,
        # which hash the run kwargs, stay the same as before these options.
        "min_iterations": p.get("min_iterations") or None,
        "plateau": None if p.get("plateau", "energy") == "energy" else p["plateau"],
    }
    baseline_names = p.get("baseline_encodings") or []
    baseline = (
        sweep(
            cls=FVQE,
            axes={"encoding": make_encodings(baseline_names, n)},
            problem_wrapper_factory=_wrap_with,
            base_run_kwargs=run_kwargs,
        )
        if baseline_names
        else []
    )
    iterative = sweep(
        cls=IterativeFVQE,
        axes={"encoding": make_encodings(p["encodings"], n)},
        problem_wrapper_factory=_wrap_with,
        base_init_kwargs={"round_improvement_base": p["round_improvement_base"]},
        base_run_kwargs={
            "n_rounds": p["rounds"],
            "round_patience": p.get("round_patience"),
            "max_total_iters": p.get("max_total_iters"),
            **run_kwargs,
        },
    )
    return dict(algorithms=baseline + iterative, **_instances(p, LehmerEncoding()))


@register_builder(
    "tsp_qaoa",
    split=split_by_size,
    split_name_keys=("size",),
    defaults={
        **_INSTANCE_DEFAULTS,
        "size": 4,
        "iters": 100,
        "shots": 1024,
        "p_layers": [1],
    },
)
def build_qaoa(p) -> dict:
    """
    QAOA on TSP (one-hot encoding, (n-1)^2 qubits), one config per depth.

    params: size/seed/instances or file, runs, iters, shots, p_layers (int or list)
    """
    layers = p["p_layers"]
    layers = layers if isinstance(layers, list) else [layers]
    algorithms = sweep(
        cls=QAOA,
        axes={"p": {f"p{d}": d for d in layers}},
        base_run_kwargs={"max_eval": p["iters"], "num_shots": p["shots"]},
    )
    return dict(algorithms=algorithms, **_instances(p, OneHotEncoding()))


# ---------------------------------------------------------------------------
# Computations
# ---------------------------------------------------------------------------


@register_computation("influence")
def influence(p: dict, encodings: list[str] | None = None, max_memory_mb: int = 1024):
    """
    Fourier-analytic influence per (instance, encoding).

    opts: encodings (default: the experiment's params.encodings), max_memory_mb.
    Needs the `influence` extra (pyfwht), imported only when enabled.
    """
    from quantum_or_problems.analysis.influence import compute_instance_influence

    return partial(
        compute_instance_influence,
        encodings=make_encodings(encodings or p["encodings"], _n_cities(p)),
        max_memory_mb=max_memory_mb,
    )
