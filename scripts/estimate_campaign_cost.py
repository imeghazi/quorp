"""
scripts/estimate_campaign_cost.py

Upper bound of the benchmark campaign's cost from the pilot runs (§5 of the
plan): the pilot measures the time per unit of work of every algorithm on a
few sizes, a power law in the number of qubits (or cities, for the
permutation-space baselines) fills in the other sizes, and every campaign
spec is expanded to bound each of its tasks:

    Iterative (IFVQE, IVQE...)  rounds x max_eval x S x (sim(qubits) + dec(encoding, m))
                                S = samples per iteration: (2 qubits + 1) x shots
                                for FVQE (parameter shift), shots for CVaR-VQE;
                                dec = decoding + cost time per sample, measured
                                locally (scripts/measure_decode_cost.py); sim =
                                simulation time per sample, from the pilot's
                                Miller runs minus Miller's dec
    QAOA                        iters x s/eval(mixer, p, size) (sizes measured)
    GRASP                       max_cost_evals x s/eval(cities)
    PBIL                        pbil_iters x s/iter(qubits)
    TwoOptDescent               measured time (negligible)

Prints, per spec: tasks, bound of the longest task, total CPU-hours, and the
suggested slurm.time table {size: 1.2 x the bound of that size's longest
task}. The bound assumes rounds never stop on the plateau (rounds stopped
at 300-430 of 1000 iterations in results/20261206-031033), so it is about
2x the actual cost; the CPU-hours are an upper bound too.

Pilots must run the same code as the campaign: dec is the batched path's
(costs_from_bits, numba for Miller), so runs from before it (e.g.
results/20261206-031033, ~20x slower decoding) would put their decoding
time into sim.

    uv run python scripts/estimate_campaign_cost.py --decode-cost results/decode_cost.json \\
        --pilot results/<pilot tag> \\
        --specs experiments/campaign/block*.yaml experiments/campaign/classical_random.yaml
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


class DecodeCost:
    """dec(encoding, m): decoding + cost seconds per sample, interpolated in m."""

    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            table = json.load(f)["seconds_per_sample"]
        self.table = {
            enc: (np.array(sorted(int(m) for m in v)), np.array([v[str(m)] for m in sorted(int(m) for m in v)]))
            for enc, v in table.items()
        }

    def __call__(self, encoding: str, m: int) -> float:
        if encoding not in self.table:
            raise KeyError(f"No decoding time for {encoding!r}: run scripts/measure_decode_cost.py.")
        ms, ss = self.table[encoding]
        return float(np.interp(m, ms, ss))  # clamped to the end values outside


def samples_per_iter(inner: str, qubits: int, shots: int) -> int:
    """Samples drawn per iteration: FVQE's parameter shift runs 2 circuits per
    parameter (one per qubit at p = 1) + the evaluation; CVaR-VQE (COBYLA)
    and PBIL one batch."""
    return (2 * qubits + 1) * shots if inner == "fvqe" else shots


def _measurements(runs: pl.DataFrame, dec: DecodeCost) -> dict:
    """{(kind, key): [(x, seconds per unit)]} from pilot runs."""
    meas = defaultdict(list)
    for r in runs.iter_rows(named=True):
        x = json.loads(r["extra"]) if r.get("extra") else {}
        t, cls, q, m = r["time_to_solution"], r["algorithm_class"], r["num_qubits"], r["problem_size"]
        if cls in ("Iterative", "IterativeFVQE"):
            inner = r.get("inner") or "fvqe"
            iters = sum(x.get("round_lengths") or [0])
            if iters:
                # Simulation time per sample: measured time per sample minus
                # the encoding's decoding time (a function of the qubits only).
                per_sample = t / max(1, x.get("n_samples_total", 0))
                sim = per_sample - dec(r["encoding"], m)
                meas[("sim", "*")].append((q, max(sim, 1e-9)))
                meas[("share", (inner, r["encoding"]))].append((m, dec(r["encoding"], m) / per_sample))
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


def task_bound(config, size, fits) -> float | None:
    """Upper bound (s) of one run of `config` at `size` cities; None if unknown."""
    cls, init, run, tags = config.cls.__name__, config.init_kwargs, config.run_kwargs, config.tags
    if cls in ("Iterative", "IterativeFVQE"):
        inner = init.get("inner", "fvqe")
        enc = tags.get("encoding")
        sim = fits.get(("sim", "*"))
        if sim is None:
            return None
        q = TSPEncoding.from_name(enc, size).num_qubits(size)
        per_iter = samples_per_iter(inner, q, run["num_shots"]) * (sim(q) + fits["dec"](enc, size))
        return run["n_rounds"] * run["max_eval"] * per_iter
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
    parser.add_argument("--decode-cost", default="results/decode_cost.json",
                        help="Output of scripts/measure_decode_cost.py.")
    args = parser.parse_args(argv)

    runs = load_results(args.pilot)
    dec = DecodeCost(args.decode_cost)
    meas = _measurements(runs, dec)
    fits = {
        k: _fit(v, extrapolate=not str(k[1]).startswith("QAOA"))
        for k, v in meas.items()
        if k[0] != "share"
    }
    fits["dec"] = dec
    print("Measured (x values):")
    for (kind, key), pts in sorted(meas.items(), key=str):
        if kind != "share":
            print(f"  {kind:5s} {str(key):40s} x={sorted({x for x, _ in pts})}")
    print("\nDecoding share of the measured time per sample (by m):")
    for (kind, key), pts in sorted(meas.items(), key=str):
        if kind == "share":
            print(f"  {key[0]:9s} {key[1]:10s} " + ", ".join(f"m={m}: {v:.0%}" for m, v in sorted(pts)))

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
