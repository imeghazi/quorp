"""
scripts/estimate_campaign_cost.py

Upper bound of the benchmark campaign's cost from the pilot runs: the
pilots measure the time per unit of work of every algorithm, and every
campaign spec is expanded to bound each of its tasks:

    Iterative (IFVQE, IVQE...)  rounds x max_eval x s/iter(inner, encoding, m)
                                (vqe inner: fvqe's s/iter with parameter
                                shift, cvar_vqe's with cobyla)
                                x drift + overhead
                                s/iter: pilot_iter(.._tsplib).yaml, rounds 1+
                                of extra.round_times (round 0 includes numba
                                compilation); drift: pilot_drift.yaml, s/iter
                                of the last rounds of a 200-round run over its
                                first rounds (>= 1); overhead: the rest of a
                                pilot run's time (compilation, 2-opt search)
    SampledVQE (plain VQE)      max_eval x s/iter(fvqe | cvar_vqe, encoding, m)
                                x drift + overhead: parameter_shift samples
                                what an FVQE iteration does (2 x params + 1
                                points), cobyla what a CVaR-VQE one does (1)
    QAOA                        iters x s/eval(mixer, p, size) (sizes measured)
    GRASP                       max_cost_evals x s/eval(cities)
    PBIL                        pbil_iters x s/iter(qubits)
    TwoOptDescent               measured time (negligible)

s/iter is measured at every size of the random grid, so the sizes in between
(TSPLIB) are interpolated; beyond the measured sizes, a power law through
the last three. An iteration does fixed work (FVQE: (2 qubits + 1) x shots
samples), the pilot's iterations being the most expensive ones (uniform
state, all outcomes distinct): the bound also assumes every round runs to
max_eval and every run to its last round (rounds stopped at 240-670 of 1000
iterations in results/20261206-031033), so it is about 2x the actual cost.

Prints, per spec: tasks, bound of the longest task, total CPU-hours, and the
suggested slurm.time table {size: margin x the bound of that size's longest
task}.

    uv run python scripts/estimate_campaign_cost.py \\
        --pilot results/<pilot tag> \\
        --specs experiments/campaign/block*.yaml experiments/campaign/classical_random.yaml \\
            experiments/campaign/tsplib_final_*.yaml
"""

import argparse
import json
from collections import defaultdict

import numpy as np
import polars as pl

from quantum_or_problems.analysis.utils import load_results
from quantum_or_problems.cli.slurm import n_shards
from quantum_or_problems.cli.spec import expand, load_spec
from quantum_or_problems.experiments import build
from quantum_or_problems.problems.travelling_salesman.encodings import TSPEncoding


DRIFT_MIN_ROUNDS = 50  # pilot runs with at least this many rounds measure the drift


def _s_per_iter(lengths, times, rounds) -> float | None:
    """Seconds per iteration over the given rounds (None if no iteration)."""
    n = sum(lengths[k] for k in rounds)
    return sum(times[k] for k in rounds) / n if n else None


def _measurements(runs: pl.DataFrame) -> dict:
    """{(kind, key): [(x, seconds per unit)]} from pilot runs."""
    meas = defaultdict(list)
    for r in runs.iter_rows(named=True):
        x = json.loads(r["extra"]) if r.get("extra") else {}
        t, cls, q, m = r["time_to_solution"], r["algorithm_class"], r["num_qubits"], r["problem_size"]
        if cls in ("Iterative", "IterativeFVQE"):
            lengths, times = x.get("round_lengths") or [], x.get("round_times") or []
            if len(times) < 2:
                continue  # pilots before round_times, or a single round: round 0 includes compilation
            key = (r.get("inner") or "fvqe", r["encoding"])
            n_rounds = len(times)
            # Long runs (pilot_drift): s/iter from the first fifth of the rounds,
            # the drift from the last fifth (not counted twice).
            k = n_rounds // 5 if n_rounds >= DRIFT_MIN_ROUNDS else n_rounds - 1
            s_iter = _s_per_iter(lengths, times, range(1, 1 + k))
            if s_iter is None:
                continue
            meas[("inner_iter", key)].append((m, s_iter))
            if n_rounds >= DRIFT_MIN_ROUNDS:
                last = _s_per_iter(lengths, times, range(n_rounds - k, n_rounds))
                if last:
                    meas[("drift", "*")].append((m, last / s_iter))
            # Outside the rounds' iterations: compilation (in round 0), move search.
            s_all = _s_per_iter(lengths, times, range(1, n_rounds))
            meas[("overhead", "*")].append((m, max(0.0, t - sum(times[1:]) - lengths[0] * s_all)))
        elif cls == "PBIL":
            n = len(r.get("energy_history") or []) + 1
            meas[("iter", ("pbil_standalone", r["encoding"]))].append((q, t / n))
        elif cls == "GRASP":
            meas[("eval", "grasp")].append((m, t / max(1, x.get("n_cost_evals_total", 1))))
        elif cls == "TwoOptDescent":
            meas[("run", "two_opt")].append((m, t))
        elif cls == "QAOA":
            n = len(r.get("energy_history") or []) or 1
            label = r["algorithm"]  # QAOA-p2-xy
            meas[("eval", label)].append((m, t / n))
    return meas


def _fit(points, extrapolate: bool = True):
    """
    Power law y = exp(a) x^b through the points (median per x); None if no
    data. Below the smallest measured x, the value at that x (a smaller
    instance is assumed not slower: fixed overheads make per-unit times
    fall with size, which a power law would blow up downwards). With
    extrapolate=False (QAOA: statevector cost is exponential), only the
    measured x are known (None elsewhere).
    """
    by_x = defaultdict(list)
    for x, y in points:
        by_x[x].append(y)
    xs = np.array(sorted(by_x), dtype=float)
    ys = np.array([np.median(by_x[x]) for x in sorted(by_x)])
    if len(xs) == 0:
        return None
    if not extrapolate:
        known = dict(zip(xs.tolist(), ys.tolist()))
        return lambda x: known.get(float(x))
    if len(xs) == 1:
        law = lambda x: float(ys[0] * x / xs[0])  # noqa: E731  (linear from one point)
    else:
        b, a = np.polyfit(np.log(xs), np.log(ys), 1)
        law = lambda x: float(np.exp(a) * x**b)  # noqa: E731
    return lambda x: law(max(x, xs[0]))


def _fit_interp(points):
    """
    s/iter(m) through measured sizes (median per m): log-log interpolation
    between them, the smallest size's value below them, a power law through
    the last three (two) sizes beyond them. None if no data.
    """
    by_x = defaultdict(list)
    for x, y in points:
        by_x[x].append(y)
    xs = np.array(sorted(by_x), dtype=float)
    ys = np.array([np.median(by_x[x]) for x in sorted(by_x)])
    if len(xs) == 0:
        return None
    if len(xs) == 1:
        return lambda x: float(ys[0] * max(x, xs[0]) / xs[0])  # linear beyond one point
    b, a = np.polyfit(np.log(xs[-3:]), np.log(ys[-3:]), 1)

    def f(x):
        if x > xs[-1]:
            return float(np.exp(a) * x**b)
        return float(np.exp(np.interp(np.log(max(x, xs[0])), np.log(xs), np.log(ys))))

    return f


def task_bound(config, size, fits) -> float | None:
    """Upper bound (s) of one run of `config` at `size` cities; None if unknown."""
    cls, init, run, tags = config.cls.__name__, config.init_kwargs, config.run_kwargs, config.tags
    if cls in ("Iterative", "IterativeFVQE"):
        inner = init.get("inner", "fvqe")
        if inner == "vqe":  # parameter shift samples as FVQE, COBYLA as CVaR-VQE (1 point)
            inner = "cvar_vqe" if tags.get("optimizer") == "cobyla" else "fvqe"
        f = fits.get(("inner_iter", (inner, tags.get("encoding"))))
        if f is None:
            return None
        return run["n_rounds"] * run["max_eval"] * f(size) * fits["drift"] + fits["overhead"]
    if cls == "SampledVQE":  # an iteration costs an FVQE one (parameter shift) or a CVaR-VQE one (COBYLA)
        like = "cvar_vqe" if tags.get("optimizer") == "cobyla" else "fvqe"
        f = fits.get(("inner_iter", (like, tags.get("encoding"))))
        return None if f is None else run["max_eval"] * f(size) * fits["drift"] + fits["overhead"]
    if cls == "PBIL":
        f = fits.get(("iter", ("pbil_standalone", tags.get("encoding")))) or fits.get(
            ("iter", ("pbil", tags.get("encoding")))
        )
        if f is None:
            return None
        q = TSPEncoding.from_name(tags["encoding"], size).num_qubits(size)
        return run["max_eval"] * f(q)
    if cls == "GRASP":
        f = fits.get(("eval", "grasp"))
        return None if f is None else run["max_cost_evals"] * f(size)
    if cls == "TwoOptDescent":
        f = fits.get(("run", "two_opt"))
        return None if f is None else f(size)
    if cls == "QAOA":
        f = fits.get(("eval", config.name))
        per_eval = None if f is None else f(size)
        return None if per_eval is None else run["max_eval"] * per_eval
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Upper bound of the campaign cost from pilot runs.")
    parser.add_argument("--pilot", nargs="+", required=True, help="Pilot run folders (results/<tag>).")
    parser.add_argument("--specs", nargs="+", required=True, help="Campaign spec files.")
    parser.add_argument("--margin", type=float, default=1.2, help="slurm.time = margin x bound.")
    args = parser.parse_args(argv)

    runs = load_results(args.pilot)
    meas = _measurements(runs)
    fits = {
        k: _fit_interp(v) if k[0] == "inner_iter" else _fit(v, extrapolate=not str(k[1]).startswith("QAOA"))
        for k, v in meas.items()
        if k[0] not in ("drift", "overhead")
    }
    drifts = [d for _, d in meas.get(("drift", "*"), [])]
    fits["drift"] = max([1.0, *drifts])
    fits["overhead"] = max([0.0, *(o for _, o in meas.get(("overhead", "*"), []))])
    print("Measured (x values):")
    for (kind, key), pts in sorted(meas.items(), key=str):
        if kind not in ("drift", "overhead"):
            print(f"  {kind:10s} {str(key):40s} x={sorted({x for x, _ in pts})}")
    print("\nDrift (s/iter of the last rounds / first rounds, pilot_drift): "
          + (", ".join(f"m={m}: {d:.2f}" for m, d in sorted(meas[("drift", "*")])) if drifts else "not measured")
          + f" -> x{fits['drift']:.2f}")
    print(f"Per-run overhead (compilation, 2-opt search): <= {fits['overhead']:.1f} s")

    grand = 0.0
    for spec_file in args.specs:
        points = expand(load_spec(spec_file))
        total, longest, missing, table = 0.0, 0.0, set(), {}
        n_tasks = 0
        for point in points:
            size = point["params"]["size"]
            algos = build(point["builder"], point["params"])["algorithms"]
            per_algo_tasks = n_shards(point) // max(1, len(algos))
            n_tasks += n_shards(point)
            worst = None
            for config in algos:
                b = task_bound(config, size, fits)
                if b is None:
                    missing.add(config.name)
                    continue
                total += b * per_algo_tasks
                worst = b if worst is None else max(worst, b)
            table[size] = worst
            longest = max(longest, worst or 0.0)
        grand += total
        print(f"\n{spec_file}: {n_tasks} tasks, longest {longest / 3600:.1f} h, "
              f"total <= {total / 3600:,.0f} CPU-h")
        print("  slurm.time: {" + ", ".join(
            f"{s}: " + (f"\"{int(np.ceil(args.margin * t / 3600))}:00:00\"" if t else "?")
            for s, t in sorted(table.items())
        ) + "}")
        if missing:
            print(f"  no pilot data for: {sorted(missing)}")
    print(f"\nCampaign total <= {grand / 3600:,.0f} CPU-h (upper bound)")


if __name__ == "__main__":
    main()
