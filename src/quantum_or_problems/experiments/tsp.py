"""
quantum_or_problems/experiments/tsp.py

TSP experiment builders and computations, referenced by name from YAML specs
(see experiments/*.yaml at the repo root).
"""

from itertools import product

from quantum_or_lib.algorithms import FVQE, QAOA, VQE
from quantum_or_lib.experiments import AlgorithmConfig, MetricsConfig, sweep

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
    {encoding.label: encoding} for spec names (see TSPEncoding.available()),
    a name optionally followed by its decoding mode ("miller94:quantum").

    Keyed by the encoding's canonical label (spec alias "graytrotter" gives
    "gray_trotter"; the name alone for classical decoding), so algorithm
    labels ("FVQE-gray_trotter") match it everywhere, e.g. in the locality
    analysis.
    """
    if isinstance(names, str):  # `--set encodings=lehmer`
        names = [names]
    try:
        encodings = [TSPEncoding.from_name(name, n_cities) for name in names]
    except ValueError as exc:
        raise SpecError(str(exc)) from None
    return {enc.label: enc for enc in encodings}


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
        "mixer": None,
    },
)
def build_qaoa(p) -> dict:
    """
    QAOA on TSP, one config per depth (and per mixer when `mixer` is set).

    params: size/seed/instances or file, runs, iters (optimizer evaluations),
            shots (final sampling), p_layers (int or list), mixer (null: the
            textbook one-hot QAOA, n^2 qubits, X mixer, uniform start, labels
            QAOA-p1...; or a list among x, xy: "xy" is the constraint-
            preserving QAOA, one_hot_fixed encoding, (n-1)^2 qubits, XY ring
            mixer per position and a valid tour as initial state; labels
            QAOA-p1-x, QAOA-p1-xy)
    """
    layers = p["p_layers"]
    layers = layers if isinstance(layers, list) else [layers]
    base_run_kwargs = {"max_eval": p["iters"], "num_shots": p["shots"]}
    mixers = p.get("mixer")
    if mixers is None:
        algorithms = sweep(
            cls=QAOA,
            axes={"p": {f"p{d}": d for d in layers}},
            base_run_kwargs=base_run_kwargs,
        )
        return dict(algorithms=algorithms, **_instances(p, OneHotEncoding()))
    mixers = mixers if isinstance(mixers, list) else [mixers]
    unknown = set(mixers) - set(_QAOA_MIXER_ENCODINGS)
    if unknown:
        raise SpecError(f"mixer must be among {list(_QAOA_MIXER_ENCODINGS)}, got {sorted(unknown)}.")
    n = _n_cities(p)
    algorithms = sweep(
        cls=QAOA,
        axes={"p": {f"p{d}": d for d in layers}, "mixer": {m: m for m in mixers}},
        problem_wrapper_factory=lambda mixer: _wrap_with(
            TSPEncoding.from_name(_QAOA_MIXER_ENCODINGS[mixer], n)
        ),
        base_run_kwargs=base_run_kwargs,
    )
    return dict(algorithms=algorithms, **_instances(p, OneHotEncoding()))


_QAOA_MIXER_ENCODINGS = {"x": "one_hot", "xy": "one_hot_fixed"}


def _as_list(v) -> list:
    return v if isinstance(v, list) else [v]


VQE_OPTIMIZERS = ("parameter_shift", "cobyla")


def vqe_optimizer(name: str, lr: float = 0.1):
    """
    Optimizer of VQE by name (tsp_vqe specs and qor solve tsp-vqe):
        parameter_shift  gradient descent with parameter-shift gradients, step lr
        cobyla           COBYLA with the relative plateau check (lr unused)
    """
    from quantum_or_lib.algorithms.optimizers.gradient_descent import GradientDescent
    from quantum_or_lib.algorithms.optimizers.gradients.parameter_shift import ParameterShift
    from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer

    if name == "parameter_shift":
        return GradientDescent(ParameterShift(), lr=lr)
    if name == "cobyla":
        return ScipyOptimizer(method="COBYLA", relative_tol=True)
    raise SpecError(f"Unknown optimizer {name!r}. Available: {list(VQE_OPTIMIZERS)}")


@register_builder(
    "tsp_vqe",
    split=split_by_size,
    split_name_keys=("size",),
    defaults={
        **_INSTANCE_DEFAULTS,
        "iters": 1000,
        "shots": 200,
        "p_layers": 1,
        "encodings": ["miller"],
        "optimizers": ["parameter_shift"],
        "lr": 0.1,
        "tol": 0.01,
        "patience": 50,
        "min_iterations": 0,
        "plateau": "energy",
        "estimation": "sampling",
    },
)
def build_vqe(p) -> dict:
    """
    Plain VQE on TSP: one run of the ansatz optimisation, no 2-opt round;
    one config per optimizer x encoding.

    The energy at theta is the mean cost of the sampled tours (estimation:
    sampling, the default) or the exact expectation value of the encoding's
    cost Hamiltonian (estimation: exact; e.g. miller94:quantum, whose HOBO
    is its cost Hamiltonian; the config name then starts with VQE-exact).
    Optimizers:
        parameter_shift  gradient descent, theta <- theta - lr x grad E, the
                         gradient by the parameter-shift rule (2 x params
                         shifted points per iteration, sampled together)
        cobyla           COBYLA (gradient-free, one circuit per iteration)

    params: size/seed/instances or file, runs, iters (max optimizer
            iterations), shots, encodings, p_layers, optimizers, lr (of
            parameter_shift), tol, patience, min_iterations, plateau
            (energy|best), estimation (sampling|exact)
    """
    estimation = p.get("estimation", "sampling")
    if estimation not in VQE.estimations:
        raise SpecError(f"estimation must be among {list(VQE.estimations)}, got {estimation!r}.")
    encodings = make_encodings(p["encodings"], _n_cities(p))
    run_kwargs = {
        "p": p["p_layers"],
        "max_eval": p["iters"],
        "num_shots": p["shots"],
        "tol": p.get("tol"),
        "patience": p["patience"],
        "min_iterations": p.get("min_iterations") or None,
        "plateau": None if p.get("plateau", "energy") == "energy" else p["plateau"],
    }
    algorithms = [
        AlgorithmConfig(
            cls=VQE,
            problem_wrapper=_wrap_with(encoding),
            tags={**({"estimation": "exact"} if estimation == "exact" else {}),
                  "optimizer": name, "encoding": enc_name},
            init_kwargs={"optimizer": vqe_optimizer(name, p["lr"]), "estimation": estimation},
            run_kwargs={k: v for k, v in run_kwargs.items() if v is not None},
        )
        for name in _as_list(p["optimizers"])
        for enc_name, encoding in encodings.items()
    ]
    return dict(algorithms=algorithms, **_instances(p, LehmerEncoding()))


# Configurations of each inner algorithm of Iterative, from the params:
# [(extra tags, init kwargs)], one per variant (vqe: one per optimizer;
# fvqe / vqe: plus the fixed-theta control when theta has "fixed").
def _inner_variants(inner: str, p) -> list[tuple[dict, dict]]:
    thetas = _as_list(p["theta"])
    unknown = set(thetas) - {"learned", "fixed"}
    if unknown:
        raise SpecError(f"theta must be among ['learned', 'fixed'], got {sorted(unknown)}.")
    if "fixed" in thetas and inner not in ("fvqe", "vqe"):
        raise SpecError(f"theta: fixed needs a parameter-shift inner (fvqe or vqe), got {inner!r}.")
    variants = []
    if "learned" in thetas:
        if inner == "vqe":
            variants += [
                ({"optimizer": name}, {"optimizer": vqe_optimizer(name, p["vqe_lr"])})
                for name in _as_list(p["vqe_optimizers"])
            ]
        elif inner == "cvar_vqe":
            variants.append(({}, {"alpha": p["cvar_alpha"]}))
        elif inner == "pbil":
            variants.append(({}, {k: p[f"pbil_{k}"] for k in ("lr", "neg_lr", "mut_p", "mut_shift")}))
        else:
            variants.append(({}, {}))
    if "fixed" in thetas:
        variants.append(({"theta": "fixed_theta"}, {"optimizer": fixed_theta_optimizer(inner)}))
    return variants


def fixed_theta_optimizer(inner: str):
    """
    Control of a parameter-shift inner: theta stays at its initial value,
    every iteration still samples theta and the parameter-shift points (the
    gradient of FVQE's filtered value, or of VQE's energy, is estimated and
    discarded), so samples and cost evaluations match the learned run.
    """
    from quantum_or_lib.algorithms.optimizers.fixed_parameters import FixedParameters
    from quantum_or_lib.algorithms.optimizers.gradients.parameter_shift import ParameterShift

    return FixedParameters(ParameterShift(), key="filtered_F" if inner == "fvqe" else "cost")


# Loop-handling variants of Iterative (tag "loop"; "plain" adds no tag).
_LOOP_VARIANTS = {
    "plain": {},
    "tabu": {"tabu": True},
    "cycle1": {"cycle_limit": 1},
    "cycle2": {"cycle_limit": 2},
}

_PBIL_DEFAULTS = dict(pbil_lr=0.1, pbil_neg_lr=0.075, pbil_mut_p=0.02, pbil_mut_shift=0.05)


@register_builder(
    "tsp_iterative",
    split=split_by_size,
    split_name_keys=("size",),
    defaults={
        **_INSTANCE_DEFAULTS,
        **_FVQE_DEFAULTS,
        **_PBIL_DEFAULTS,
        "encodings": ["miller"],
        "inners": ["fvqe"],
        "recenters": ["two_opt_best"],
        "loop_variants": ["plain"],
        "inner_iters": None,
        "rounds": 101,
        "tol": 0.01,
        "patience": 50,
        "min_iterations": 0,
        "plateau": "energy",
        "round_patience": None,
        "max_total_iters": None,
        "cvar_alpha": 0.1,
        "vqe_optimizers": ["parameter_shift"],
        "vqe_lr": 0.1,
        "theta": ["learned"],
    },
)
def build_iterative(p) -> dict:
    """
    Iterative framework (see algorithms/iterative.py): one config per
    inner (x optimizer for vqe) x recenter x encoding x loop variant. Labels
    "Iterative-<inner>[-<optimizer>]-<recenter>-<encoding>[-<loop>]", e.g.
    Iterative-fvqe-two_opt_best-miller (IFVQE),
    Iterative-vqe-parameter_shift-two_opt_best-miller (IVQE: plain sampled
    VQE inner), Iterative-cvar_vqe-two_opt_best-miller (CVaR-VQE inner),
    Iterative-fvqe-random_permutation-miller (recentering on a random tour),
    Iterative-fvqe-fixed_theta-two_opt_best-miller (theta never learned).

    params: size/seed/instances or file, runs, encodings, inners (fvqe, vqe,
            cvar_vqe, pbil), recenters (two_opt_best, two_opt_sample,
            two_opt_random, random_permutation), loop_variants (plain, tabu, cycle1, cycle2),
            rounds (K_max + 1), iters (max inner iterations per round;
            inner_iters {inner: iters} overrides it per inner), shots,
            p_layers, tau, tol, patience, min_iterations, plateau,
            round_patience, max_total_iters, vqe_optimizers (parameter_shift,
            cobyla), vqe_lr (of parameter_shift), theta (learned, fixed: the
            fvqe / vqe control whose theta stays at its initial value, same
            samples per iteration), cvar_alpha, pbil_lr,
            pbil_neg_lr, pbil_mut_p, pbil_mut_shift
    """
    from quantum_or_problems.problems.travelling_salesman.algorithms.iterative import (
        INNER,
        RECENTER,
        RECENTER_ALIASES,
        Iterative,
    )

    n = _n_cities(p)
    encodings = make_encodings(p["encodings"], n)
    inner_iters = p.get("inner_iters") or {}
    algorithms = []
    for inner in _as_list(p["inners"]):
        if inner not in INNER:
            raise SpecError(f"Unknown inner {inner!r}. Available: {list(INNER)}")
        for recenter in _as_list(p["recenters"]):
            recenter = RECENTER_ALIASES.get(recenter, recenter)
            if recenter not in RECENTER:
                raise SpecError(f"Unknown recenter {recenter!r}. Available: {list(RECENTER)}")
            for variant in _as_list(p["loop_variants"]):
                if variant not in _LOOP_VARIANTS:
                    raise SpecError(
                        f"Unknown loop variant {variant!r}. Available: {list(_LOOP_VARIANTS)}"
                    )
                for (inner_tags, inner_init), (enc_name, encoding) in product(
                    _inner_variants(inner, p), encodings.items()
                ):
                    run_kwargs = {
                        "n_rounds": p["rounds"],
                        "p": p["p_layers"],
                        "max_eval": inner_iters.get(inner, p["iters"]),
                        "num_shots": p["shots"],
                        "tau": p.get("tau") if inner == "fvqe" else None,
                        "tol": p.get("tol"),
                        "patience": p["patience"],
                        "min_iterations": p.get("min_iterations") or None,
                        "plateau": None if p.get("plateau", "energy") == "energy" else p["plateau"],
                        "round_patience": p.get("round_patience"),
                        "max_total_iters": p.get("max_total_iters"),
                        **_LOOP_VARIANTS[variant],
                    }
                    tags = {"inner": inner, **inner_tags, "recenter": recenter, "encoding": enc_name}
                    if variant != "plain":
                        tags["loop"] = variant
                    algorithms.append(
                        AlgorithmConfig(
                            cls=Iterative,
                            problem_wrapper=_wrap_with(encoding),
                            tags=tags,
                            init_kwargs={
                                "inner": inner,
                                "recenter": recenter,
                                **inner_init,
                            },
                            run_kwargs={k: v for k, v in run_kwargs.items() if v is not None},
                        )
                    )
    return dict(algorithms=algorithms, **_instances(p, LehmerEncoding()))


@register_builder(
    "tsp_classical",
    split=split_by_size,
    split_name_keys=("size",),
    defaults={
        **_INSTANCE_DEFAULTS,
        **_PBIL_DEFAULTS,
        "classical": ["two_opt", "grasp", "pbil"],
        "grasp_alpha": 0.2,
        "max_cost_evals": 10_000_000,
        "grasp_stop_at_optimum": True,
        "pbil_encodings": ["miller"],
        "pbil_iters": 1000,
        "pbil_shots": 200,
        "pbil_tol": None,
        "pbil_patience": 50,
    },
)
def build_classical(p) -> dict:
    """
    Classical baselines (see algorithms/classical.py), seeded per (instance,
    run) like the quantum runs, hence paired with them.

    two_opt: TwoOptDescent from a random tour to the 2-opt local optimum
             (extra.move_costs: cost after each move). Label "TwoOptDescent".
    grasp:   GRASP until the instance's known optimum is reached
             (grasp_stop_at_optimum) or max_cost_evals cost evaluations are
             used; grasp_alpha (a list makes one config per value). Labels
             "GRASP-a0.2".
    pbil:    PBIL on the bits of each of pbil_encodings, pbil_iters
             iterations of pbil_shots samples (pbil_tol/pbil_patience:
             FVQE-like plateau stop, null: none). Labels "PBIL-miller".

    params: size/seed/instances or file, runs, classical, grasp_alpha,
            grasp_stop_at_optimum, max_cost_evals, pbil_encodings, pbil_iters, pbil_shots,
            pbil_tol, pbil_patience, pbil_lr, pbil_neg_lr, pbil_mut_p,
            pbil_mut_shift
    """
    from quantum_or_problems.problems.travelling_salesman.algorithms.classical import (
        GRASP,
        PBIL,
        TwoOptDescent,
    )

    wanted = p["classical"] if isinstance(p["classical"], list) else [p["classical"]]
    unknown = set(wanted) - {"two_opt", "grasp", "pbil"}
    if unknown:
        raise SpecError(f"classical must be among two_opt, grasp, pbil; got {sorted(unknown)}.")
    algorithms = []
    if "two_opt" in wanted:
        algorithms.append(AlgorithmConfig(cls=TwoOptDescent))
    if "grasp" in wanted:
        alphas = p["grasp_alpha"] if isinstance(p["grasp_alpha"], list) else [p["grasp_alpha"]]
        algorithms += [
            AlgorithmConfig(
                cls=GRASP,
                tags={"alpha": f"a{a}"},
                init_kwargs={"alpha": a},
                run_kwargs={
                    "max_cost_evals": p["max_cost_evals"],
                    "stop_at_optimum": p["grasp_stop_at_optimum"],
                },
            )
            for a in alphas
        ]
    if "pbil" in wanted:
        algorithms += sweep(
            cls=PBIL,
            axes={"encoding": make_encodings(p["pbil_encodings"], _n_cities(p))},
            problem_wrapper_factory=_wrap_with,
            base_init_kwargs={k: p[f"pbil_{k}"] for k in ("lr", "neg_lr", "mut_p", "mut_shift")},
            base_run_kwargs={
                "max_eval": p["pbil_iters"],
                "num_shots": p["pbil_shots"],
                "tol": p.get("pbil_tol"),
                "patience": p["pbil_patience"],
            },
        )
    return dict(algorithms=algorithms, **_instances(p, OneHotEncoding()))


# ---------------------------------------------------------------------------
# Computations
# ---------------------------------------------------------------------------


@register_computation("influence")
def influence(p: dict, encodings: list[str] | None = None, max_memory_mb: int = 1024):
    """
    Fourier-analytic influence per (instance, encoding): exact (when the 2^q
    evaluations fit in max_memory_mb) and Monte-Carlo estimated.

    opts: encodings (default: the encodings of the shard's own algorithms,
    so with one task per run each task computes only its algorithm's
    encoding), max_memory_mb. Needs the `influence` extra (pyfwht) for the
    exact values, imported only when enabled.
    """
    from quantum_or_problems.analysis.influence import compute_instance_influence

    n = _n_cities(p)

    def compute(ctx):
        names = encodings or list(
            dict.fromkeys(item.algo_config.tags["encoding"] for item in ctx.work_items)
        )
        return compute_instance_influence(
            ctx, encodings=make_encodings(names, n), max_memory_mb=max_memory_mb
        )

    return compute