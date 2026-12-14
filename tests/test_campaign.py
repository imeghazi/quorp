"""
Tests of the benchmark-campaign additions: 2-opt helpers, the Iterative
framework (inners, recenterings, loop detection), classical baselines,
QAOA-XY, the random-optima cache, the new builders and SLURM options.
"""

import itertools

import numpy as np
import pytest
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.experiments import sharding
from quantum_or_lib.runners.numpy_runner import NumpyFastRunner

from quantum_or_problems.cli.slurm import n_shards, render, time_for_size
from quantum_or_problems.experiments import build
from quantum_or_problems.experiments.registry import SpecError
from quantum_or_problems.problems.travelling_salesman import random_optima
from quantum_or_problems.problems.travelling_salesman.algorithms.classical import (
    GRASP,
    PBIL,
    TwoOptDescent,
)
from quantum_or_problems.problems.travelling_salesman.algorithms.iterative import (
    Iterative,
    canonical_tour_hash,
)
from quantum_or_problems.problems.travelling_salesman.algorithms.local_search.two_opt import (
    best_improving_2opt_move,
    best_improving_2opt_move_by_avg_gain,
    best_improving_2opt_move_np,
    random_2opt_move,
    tour_length,
    two_opt_descent,
)
from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem

SILENT = OutputLevel.SILENT
FAST = dict(p=1, max_eval=8, num_shots=30, tol=0.01, patience=4)


def _dist(n, seed, integer=False):
    rng = np.random.default_rng(seed)
    pts = rng.random((n, 2))
    d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    return np.round(d * 10) if integer else d


# --------------------------------------------------------------------- 2-opt


@pytest.mark.parametrize("seed", range(40))
def test_vectorized_2opt_matches_python(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 25))
    d = _dist(n, seed, integer=seed % 2 == 0)  # integer distances: ties
    tour = list(rng.permutation(n))
    a, b = best_improving_2opt_move(tour, d), best_improving_2opt_move_np(tour, d)
    assert (a is None) == (b is None)
    if a is not None:
        np.testing.assert_array_equal(a, b)


def test_avg_gain_move_is_found():
    """The 'sample' recentering picked the largest key, never a move."""
    d = _dist(9, 0)
    rng = np.random.default_rng(1)
    sample = [list(rng.permutation(9)) for _ in range(10)]
    assert best_improving_2opt_move_by_avg_gain(sample, d) is not None


def test_random_move_valid_and_descent_local_optimum():
    rs = np.random.RandomState(0)
    for _ in range(50):
        move = random_2opt_move(7, rs)
        assert sorted(move) == list(range(7)) and not (move == np.arange(7)).all()
    d = _dist(12, 3)
    tour, costs, n_pairs = two_opt_descent(list(range(12)), d)
    assert costs[0] >= costs[-1] and all(np.diff(costs) < 0)
    assert costs[-1] == pytest.approx(tour_length(tour, d))
    assert best_improving_2opt_move(tour, d) is None
    assert n_pairs == len(costs) * 12 * 11 // 2  # one search per move + the last


def test_canonical_hash():
    t = [0, 3, 1, 4, 2]
    assert canonical_tour_hash(t) == canonical_tour_hash(t[2:] + t[:2])  # rotation
    assert canonical_tour_hash(t) == canonical_tour_hash(t[::-1])  # direction
    assert canonical_tour_hash(t) != canonical_tour_hash([0, 1, 2, 3, 4])


# ------------------------------------------------------------------ Iterative


def _iterative(inner, recenter, seed=0, n=7, **run):
    problem = TSPProblem.load(size=n, seed=2, encoding="miller")
    np.random.seed(seed)
    alg = Iterative(problem, NumpyFastRunner(), inner=inner, recenter=recenter)
    return problem, alg, alg.run(n_rounds=run.pop("n_rounds", 6), output_level=SILENT, **FAST, **run)


@pytest.mark.parametrize(
    "inner,recenter",
    [("fvqe", "two_opt_best"), ("fvqe", "two_opt_random"), ("fvqe", "two_opt_sample"),
     ("fvqe", "random_permutation"), ("vqe", "two_opt_best"), ("cvar_vqe", "two_opt_best"),
     ("pbil", "two_opt_best")],
)
def test_iterative_counters(inner, recenter):
    problem, alg, r = _iterative(inner, recenter)
    x = r.extra
    assert x["inner"] == inner and x["recenter"] == recenter
    assert x["n_cost_evals_total"] == x["n_samples_total"] + x["n_2opt_pairs_tested"]
    assert len(x["round_cost_evals"]) == x["num_rounds_used"]
    assert x["round_cost_evals"] == sorted(x["round_cost_evals"])
    assert len(x["round_base_tours"]) == x["n_2opt_moves"]
    assert problem.cost(alg.decode(r.final_best_bitstring)) == pytest.approx(r.final_best_cost)
    if recenter in ("two_opt_random", "random_permutation"):
        assert x["stop_reason"] == "max_rounds" and x["n_2opt_pairs_tested"] == 0


def test_random_permutation_recenters_on_a_uniformly_random_tour():
    """The move is np.random.permutation(n): the next round's base tour is a
    uniformly random tour, whatever the round found."""
    from quantum_or_problems.problems.travelling_salesman.algorithms.iterative import RECENTER

    problem, alg, r = _iterative("fvqe", "random_permutation", n_rounds=3)
    assert r.extra["n_2opt_moves"] == 2 and r.extra["stop_reason"] == "max_rounds"
    tour = list(range(problem.n_cities))
    np.random.seed(11)
    moves, n_evals = RECENTER["random_permutation"](alg, tour, None, False)
    np.random.seed(11)
    assert n_evals == 0 and len(moves) == 1
    np.testing.assert_array_equal(moves[0], np.random.permutation(problem.n_cities))


def test_iterative_is_seeded():
    a = _iterative("fvqe", "two_opt_random", seed=5)[2]
    b = _iterative("fvqe", "two_opt_random", seed=5)[2]
    timeless = lambda x: {k: v for k, v in x.items() if k != "round_times"}  # noqa: E731  (wall times)
    assert timeless(a.extra) == timeless(b.extra) and a.final_best_cost == b.final_best_cost
    assert len(a.extra["round_times"]) == a.extra["num_rounds_used"]


def test_tabu_never_revisits_and_cycle_limit_stops():
    x = _iterative("fvqe", "two_opt_random", n=5, n_rounds=25, tabu=True)[2].extra
    assert x["n_revisits"] == 0 and len(set(x["round_base_tours"])) == x["n_2opt_moves"]
    # 5 cities: 12 tours, so 25 random moves must revisit one.
    y = _iterative("fvqe", "two_opt_random", n=5, n_rounds=25)[2].extra
    assert y["n_revisits"] > 0 and y["first_cycle_round"] is not None
    z = _iterative("fvqe", "two_opt_random", n=5, n_rounds=25, cycle_limit=1)[2].extra
    assert z["stop_reason"] == "cycle" and z["n_revisits"] == 1


def test_iterative_rejects_unknown_names():
    problem = TSPProblem.load(size=5, seed=0, encoding="miller")
    with pytest.raises(ValueError, match="inner"):
        Iterative(problem, NumpyFastRunner(), inner="nope")
    with pytest.raises(ValueError, match="recenter"):
        Iterative(problem, NumpyFastRunner(), recenter="nope")


# ------------------------------------------------------------------ classical


def test_classical_baselines():
    problem = TSPProblem.load(size=9, seed=4, encoding="miller")
    np.random.seed(0)
    r = TwoOptDescent(problem).run(output_level=SILENT)
    assert r.extra["stop_reason"] == "local_optimum"
    assert r.final_best_cost == pytest.approx(problem.cost(r.extra["tour"]))
    np.random.seed(0)
    g = GRASP(problem, alpha=0.3).run(max_cost_evals=20_000, output_level=SILENT)
    assert g.extra["n_cost_evals_total"] >= 20_000 > g.extra["restart_evals"][-2]
    assert g.histories["best_cost_history"] == sorted(g.histories["best_cost_history"], reverse=True)
    np.random.seed(0)
    p = PBIL(problem).run(max_eval=20, num_shots=40, output_level=SILENT)
    assert p.extra["n_samples"] == 40 * 21 and len(p.final_params) == problem.num_qubits
    assert p.final_best_cost <= min(p.histories["best_cost_history"]) + 1e-12


def test_cvar():
    from quantum_or_lib.algorithms.cvar_vqe import cvar

    assert cvar(np.array([3.0, 1.0, 2.0]), np.array([2, 1, 1]), 0.5) == pytest.approx(1.5)
    assert cvar(np.array([3.0, 1.0]), np.array([1, 1]), 1.0) == pytest.approx(2.0)


# --------------------------------------------------------------------- QAOA-XY


def test_qaoa_xy_hamiltonian_and_mixer():
    problem = TSPProblem.load(size=5, seed=1, encoding="one_hot_fixed")
    enc, n = problem.encoding, 5
    H = problem.get_cost_hamiltonian()

    def energy(bits):
        z = [1 - 2 * int(b) for b in bits]
        return sum(c * np.prod([z[i] for i, ch in enumerate(s) if ch == "Z"]) for c, s in H)

    for perm in itertools.permutations(range(1, n)):
        tour = [0, *perm]
        bits = enc.encode(tour, n)
        assert enc.decode(bits, n) == tour
        assert energy(bits) + problem._energy_offset == pytest.approx(problem.cost(tour))
    mixer = problem.get_mixer_hamiltonian()
    assert {s.replace("I", "") for _, s in mixer} == {"XX", "YY"}
    # Valid tour as initial state + XY mixer per position: every sample keeps
    # exactly one city per position (one position per city is only enforced
    # by the penalty, so invalid tours can still be sampled).
    from quantum_or_lib.algorithms import QAOA

    small = TSPProblem.load(size=4, seed=1, encoding="one_hot_fixed")
    np.random.seed(0)
    r = QAOA(small, NumpyFastRunner()).run(p=1, max_eval=5, num_shots=200, output_level=SILENT)
    for b in r.final_counts:
        for t in range(1, 4):
            assert sum(b[enc.qubit(c, t, 4)] == "1" for c in range(1, 4)) == 1


# ---------------------------------------------------------------- optima cache


def test_random_optimum_cache(monkeypatch):
    p = TSPProblem.load(size=6, seed=123)
    exact = p.solve_exactly()
    monkeypatch.setattr(
        random_optima, "_table",
        lambda: {p.instance_id: {"tour": exact["tour"], "cost": exact["cost"], "source": "exact"}},
    )
    q = TSPProblem.load(size=6, seed=123, encoding="miller")
    assert q.known_optimum["cost"] == pytest.approx(exact["cost"])
    assert "cache" in q.known_optimum["source"]
    monkeypatch.setattr(
        random_optima, "_table",
        lambda: {p.instance_id: {"tour": exact["tour"], "cost": exact["cost"] + 1, "source": "exact"}},
    )
    with pytest.warns(UserWarning, match="cache entry ignored"):
        assert TSPProblem.load(size=6, seed=123).known_optimum is None


# ------------------------------------------------------------ builders & SLURM


def test_builders_labels_and_ifvqe_config_id():
    algos = build("tsp_iterative", dict(
        size=8, inners=["fvqe", "cvar_vqe"], recenters=["two_opt_best", "two_opt_random"],
        loop_variants=["plain", "tabu"], encodings=["miller"],
    ))["algorithms"]
    names = [a.name for a in algos]
    assert len(set(names)) == len(names) == 8
    assert "Iterative-fvqe-two_opt_best-miller" in names
    assert "Iterative-cvar_vqe-two_opt_random-miller-tabu" in names
    # Same config as results/20261206-031033 (IterativeFVQE-miller on gr24).
    ifvqe = build("tsp_ifvqe_encodings", dict(
        file=["instances/tsplib/gr24.tsp"], opt_file="auto", size=24, runs=5, iters=1000,
        shots=200, rounds=201, tol=0.01, patience=50, encodings=["miller"], baseline_encodings=[],
    ))["algorithms"]
    assert [a.config_id for a in ifvqe] == ["4ec2fcfa"]
    classical = build("tsp_classical", dict(size=8, grasp_alpha=[0.1, 0.3]))["algorithms"]
    assert [a.name for a in classical] == ["TwoOptDescent", "GRASP-a0.1", "GRASP-a0.3", "PBIL-miller"]
    with pytest.raises(SpecError):
        build("tsp_iterative", dict(size=8, inners=["nope"]))
    ivqe = build("tsp_iterative", dict(size=8, inners=["vqe"], vqe_optimizers=["parameter_shift", "cobyla"],
                                       vqe_lr=0.2, encodings=["miller"]))["algorithms"]
    assert [a.name for a in ivqe] == [
        "Iterative-vqe-parameter_shift-two_opt_best-miller", "Iterative-vqe-cobyla-two_opt_best-miller",
    ]
    assert "lr=0.2" in ivqe[0].init_kwargs["optimizer"].config_repr()
    assert "tau" not in ivqe[0].run_kwargs
    fixed = build("tsp_iterative", dict(size=8, inners=["fvqe", "vqe"], theta=["learned", "fixed"],
                                        encodings=["miller"]))["algorithms"]
    assert [a.name for a in fixed] == [
        "Iterative-fvqe-two_opt_best-miller", "Iterative-fvqe-fixed_theta-two_opt_best-miller",
        "Iterative-vqe-parameter_shift-two_opt_best-miller", "Iterative-vqe-fixed_theta-two_opt_best-miller",
    ]
    reprs = [a.init_kwargs.get("optimizer") and a.init_kwargs["optimizer"].config_repr() for a in fixed]
    assert "FixedParameters" in reprs[1] and "key=filtered_F" in reprs[1] and "key=cost" in reprs[3]
    # the learned IFVQE config is unchanged by the theta axis
    assert fixed[0].config_id == build("tsp_iterative", dict(size=8, encodings=["miller"]))["algorithms"][0].config_id
    with pytest.raises(SpecError):
        build("tsp_iterative", dict(size=8, inners=["cvar_vqe"], theta=["fixed"]))


def test_vqe_builder_is_a_single_plain_sampled_vqe_run():
    from quantum_or_lib.algorithms import VQE

    algos = build("tsp_vqe", dict(size=6, iters=7, shots=50, lr=0.3, optimizers=["parameter_shift", "cobyla"],
                                  encodings=["miller", "lehmer"]))["algorithms"]
    assert [a.name for a in algos] == [
        "VQE-parameter_shift-miller", "VQE-parameter_shift-lehmer",
        "VQE-cobyla-miller", "VQE-cobyla-lehmer",
    ]
    assert all(a.cls is VQE and a.init_kwargs["estimation"] == "sampling" for a in algos)
    reprs = [a.init_kwargs["optimizer"].config_repr() for a in algos]
    assert "lr=0.3" in reprs[0] and "ParameterShift" in reprs[0] and "COBYLA" in reprs[2]
    assert algos[0].run_kwargs == {"p": 1, "max_eval": 7, "num_shots": 50, "tol": 0.01, "patience": 50}
    with pytest.raises(SpecError):
        build("tsp_vqe", dict(size=6, optimizers=["adam"]))
    exact = build("tsp_vqe", dict(size=5, estimation="exact", encodings=["miller94:quantum"]))["algorithms"]
    assert [a.name for a in exact] == ["VQE-exact-parameter_shift-miller94:quantum"]
    assert exact[0].init_kwargs["estimation"] == "exact"
    with pytest.raises(SpecError):
        build("tsp_vqe", dict(size=6, estimation="analytic"))


def test_slurm_items_time_table_and_concurrency():
    point = {
        "name": "t", "builder": "tsp_classical", "runner": "numpy",
        "params": {"size": 14, "instances": 3, "runs": 2, "classical": ["two_opt", "grasp"]},
        "output": {"dir": "results", "format": "parquet", "level": "compact"},
        "slurm": {"shards": "items", "max_concurrent": 7,
                  "time": {12: "1:00:00", 20: "5:00:00"}},
    }
    assert n_shards(point) == 3 * 2 * 2
    script = render(point, "spec.yaml", "/w", "tag")
    assert "--array=0-11%7" in script and "--time=5:00:00" in script
    assert time_for_size({12: "a", 20: "b"}, 12) == "a"
    with pytest.raises(SpecError):
        time_for_size({12: "a"}, 13)
    items = list(range(10))
    parts = [sharding.by_item(items, k, 10) for k in range(10)]
    assert sorted(sum(parts, [])) == items and all(len(p) == 1 for p in parts)
    with pytest.raises(ValueError):
        sharding.by_item(items, 0, 11)


@pytest.mark.parametrize("n", [3, 12])
def test_unmerged_shards_are_all_read(tmp_path, n):
    """From 10 shards the writer zero-pads (runs-01_of_12): every shard is read."""
    import polars as pl
    from quantum_or_lib.io import build_path

    from quantum_or_problems.analysis.utils import _read_kind

    for i in range(n):
        path = build_path(str(tmp_path), "", "", "parquet", kind="runs", shard_id=i, n_shards=n, include_id=False)
        pl.DataFrame({"algorithm": ["A"], "instance_id": ["x"], "run_index": [i]}).write_parquet(path)
    runs = _read_kind(str(tmp_path), "runs", dedup_by=("algorithm", "instance_id", "run_index"))
    assert sorted(runs["run_index"].to_list()) == list(range(n))


def test_merge_skips_unfinished_experiments_and_merges_the_others(tmp_path, capsys):
    """qor merge on a run folder: an experiment with missing shard files is
    reported and left alone, the complete ones are still merged (exit 1)."""
    import polars as pl

    from quantum_or_problems.cli.__main__ import main

    for name, present in (("a_done", [1, 2, 3]), ("b_running", [1, 3])):
        exp = tmp_path / name
        exp.mkdir()
        for i in present:
            pl.DataFrame({"x": [i]}).write_parquet(exp / f"influence-{i}_of_3.parquet")
    assert main(["merge", str(tmp_path)]) == 1
    assert sorted(pl.read_parquet(tmp_path / "a_done" / "influence-merged.parquet")["x"]) == [1, 2, 3]
    assert not (tmp_path / "b_running" / "influence-merged.parquet").exists()
    assert "b_running (influence: 1/3 missing (files [2]" in capsys.readouterr().err


@pytest.mark.parametrize("optimizer", ["parameter_shift", "cobyla"])
def test_qor_solve_tsp_vqe(optimizer, capsys):
    from quantum_or_problems.solvers import main

    main("tsp-vqe", ["--size", "6", "--encoding", "miller", "--optimizer", optimizer,
                     "--iters", "3", "--shots", "20", "--output", "silent"])
    out = capsys.readouterr().out
    assert f"=== VQE-{optimizer}-miller on random_n6_seed0" in out
    assert "Gap" in out


# ------------------------------------------------------------- spec checks


def _spec(**extra):
    return {"name": "t", "builder": "tsp_iterative", "grid": {"size": [6, 8]},
            "params": {"encodings": ["miller", "lehmer"]}, **extra}


def test_spec_rejects_unknown_params_with_a_suggestion():
    from quantum_or_problems.cli.spec import expand

    bad = _spec(overrides=[{"when": {"size": 6}, "set": {"rencenters": ["two_opt_random"]}}])
    with pytest.raises(SpecError, match="did you mean 'recenters'"):
        expand(bad)
    with pytest.raises(SpecError, match="rencenters"):
        expand(_spec(), {"rencenters": ["two_opt_random"]})


def test_spec_override_cannot_select_elements_of_a_list_param():
    from quantum_or_problems.cli.spec import expand

    bad = _spec(overrides=[{"when": {"encodings": ["miller"]},
                            "set": {"recenters": ["two_opt_random"]}}])
    with pytest.raises(SpecError, match="list param"):
        expand(bad)


def test_spec_warns_on_an_override_matching_no_point(capsys):
    from quantum_or_problems.cli.spec import expand

    points = expand(_spec(overrides=[{"when": {"size": 8}, "set": {"iters": 5}},
                                     {"when": {"size": 99}, "set": {"iters": 7}}]))
    assert [p["params"]["iters"] for p in points] == [100, 5]
    err = capsys.readouterr().err
    assert "size': 99" in err and "size': 8" not in err


def test_all_experiment_specs_expand():
    import glob

    from quantum_or_problems.cli.spec import expand, load_spec

    for path in glob.glob("experiments/**/*.yaml", recursive=True):
        assert expand(load_spec(path)), path


def test_grasp_stops_at_the_known_optimum():
    np.random.seed(0)
    problem = TSPProblem.load(size=6, seed=0, encoding="miller")
    assert problem.known_optimum is not None
    res = GRASP(problem, alpha=1).run(max_cost_evals=10**7, output_level=SILENT)
    assert res.extra["stop_reason"] == "optimum"
    assert res.final_best_cost == pytest.approx(problem.known_optimum["cost"])
    assert res.extra["n_cost_evals_total"] < 10**7
    np.random.seed(0)
    full = GRASP(problem, alpha=1).run(max_cost_evals=10**4, stop_at_optimum=False,
                                       output_level=SILENT)
    assert full.extra["stop_reason"] == "max_cost_evals"
