"""
qor — solve one instance with one algorithm, and run, submit and merge
experiments described by YAML specs.

    qor solve  tsp-fvqe --size 6 --encoding miller          # one solver on one instance
    qor solve  tsp-ifvqe --help                             # a solver's options
    qor run    experiments/tsp_ifvqe.yaml [--set size=8 iters=50]   # size=[8,10] narrows the grid
    qor submit experiments/tsp_ifvqe.yaml [--set ...] [--dry-run]
    qor merge  results/<tag>                 # every experiment of a run (or one folder)
    qor run    results/<tag>/<folder>/<folder>.yaml         # re-run a past experiment (its manifest)
    qor list                                                # solvers, builders (+ defaults), computations
    qor show   experiments/tsp_ifvqe.yaml [--set ...]       # resolved points
    qor analyse influence --sizes 4 5 6 --encodings lehmer miller   # influence of encodings
"""

import argparse
import os
import sys

import yaml


def _points(args):
    from quantum_or_problems.cli.spec import expand, load_spec, parse_sets

    return expand(load_spec(args.spec), parse_sets(args.set))


def cmd_run(args) -> int:
    from quantum_or_lib.experiments import ShardContext

    from quantum_or_problems.cli.launch import run_point

    points = _points(args)
    if len(points) > 1 and os.environ.get("SLURM_ARRAY_TASK_ID"):
        print("Error: a SLURM task must run a single grid point.", file=sys.stderr)
        return 2
    # One tag for the whole invocation: every point lands in results/<tag>/.
    run_tag = ShardContext.from_env(args.tag).run_tag
    for point in points:
        run_point(point, spec_path=args.spec, run_tag=run_tag)
    print(f"Results under {os.path.join(points[0]['output']['dir'], run_tag)}/")
    return 0


def cmd_solve(args) -> int:
    from quantum_or_problems.solvers import main as solve_main

    solve_main(args.solver, args.args, prog=f"qor solve {args.solver}")
    return 0


def cmd_submit(args) -> int:
    from quantum_or_lib.experiments import new_run_tag

    from quantum_or_problems.cli.slurm import load_env, submit

    load_env(args.env)
    run_tag = args.tag or new_run_tag()
    points = _points(args)
    for point in points:
        submit(
            point,
            workdir=os.getcwd(),
            run_tag=run_tag,
            logs_dir=args.logs,
            dry_run=args.dry_run,
        )
    if not args.dry_run:
        print(f"Run tag {run_tag}: results/{run_tag}/, logs/{run_tag}/")
    return 0


def cmd_show(args) -> int:
    from quantum_or_problems.cli.slurm import load_env, n_shards, sbatch_options

    load_env(args.env)
    for point in _points(args):
        point = dict(point, _shards=n_shards(point), _sbatch=sbatch_options(point))
        print(yaml.safe_dump(point, sort_keys=False))
        print("---")
    return 0


def cmd_merge(args) -> int:
    from quantum_or_lib.experiments import merge_experiment
    from quantum_or_lib.io import find_shard_groups

    status = 0
    for path in args.dirs:
        if not os.path.isdir(path):
            print(f"Not a directory: {path}", file=sys.stderr)
            status = 2
            continue
        # A run folder (results/<tag>) holds one sub-folder per experiment.
        targets = [path] if find_shard_groups(path) else sorted(
            os.path.join(path, d)
            for d in os.listdir(path)
            if os.path.isdir(os.path.join(path, d))
            and find_shard_groups(os.path.join(path, d))
        )
        if not targets:
            print(f"No shard files found in {path}.", file=sys.stderr)
        for exp_dir in targets:
            # An experiment whose tasks have not all finished is reported and
            # skipped; the others are still merged.
            missing = _missing_shards(exp_dir)
            if missing:
                print(f"Incomplete, not merged: {exp_dir} ({missing})", file=sys.stderr)
                status = 1
                continue
            merge_experiment(exp_dir, delete_shards=args.delete_shards)
    return status


def _missing_shards(exp_dir: str) -> str:
    """Shard files not yet written in exp_dir, as "kind: k/n missing (ids)"; "" if none."""
    from quantum_or_lib.io import build_path, find_shard_groups
    from quantum_or_lib.io.format import OutputFormat

    parts = []
    for (kind, ext), n in find_shard_groups(exp_dir).items():
        absent = [
            i + 1
            for i in range(n)
            if not os.path.exists(
                build_path(exp_dir, "", "", OutputFormat(ext), kind=kind, shard_id=i, n_shards=n, include_id=False)
            )
        ]
        if absent:
            parts.append(f"{kind}: {len(absent)}/{n} missing (files {absent}, SLURM array index = file - 1)")
    return "; ".join(parts)


def cmd_analyse_influence(args) -> int:
    from quantum_or_lib.io import write_frame
    from quantum_or_lib.io.format import infer_format

    from quantum_or_problems.analysis.influence import (
        INFLUENCE_NESTED_COLUMNS,
        run_influence_study,
        summarize_influence,
    )
    from quantum_or_problems.problems.travelling_salesman.encodings import TSPEncoding

    if not args.sizes and not args.file:
        print("qor analyse influence: give --sizes and/or --file.", file=sys.stderr)
        return 2
    try:
        encodings = TSPEncoding.resolve_names(args.encodings)
    except ValueError as exc:
        print(f"qor analyse influence: {exc}", file=sys.stderr)
        return 2
    df = run_influence_study(
        encodings,
        sizes=args.sizes or [],
        n_instances=args.instances,
        base_seed=args.seed,
        files=args.file or [],
        max_memory_mb=args.max_memory_mb,
        max_qubits=args.max_qubits,
    )
    import polars as pl

    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4, tbl_hide_dataframe_shape=True,
                   tbl_width_chars=200):
        print(summarize_influence(df))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        write_frame(df, args.out, infer_format(args.out), nested_columns=INFLUENCE_NESTED_COLUMNS)
        print(f"{df.height} rows (instance x encoding) written to {args.out}")
    return 0


def cmd_list(args) -> int:
    from quantum_or_problems.experiments import BUILDERS, COMPUTATIONS, builder_defaults
    from quantum_or_problems.experiments.runners import RUNNER_NAMES
    from quantum_or_problems.solvers import SOLVERS

    def first_line(fn):
        return ((fn.__doc__ or "").strip().splitlines() or [""])[0]

    print("Solvers (`qor solve <name> --help`):")
    print("  " + ", ".join(SOLVERS))
    print("Builders (defaults: params a spec does not set):")
    for name, fn in sorted(BUILDERS.items()):
        print(f"  {name:24s} {first_line(fn)}")
        defaults = builder_defaults(name)
        if defaults:
            print(" " * 27 + ", ".join(f"{k}={v}" for k, v in defaults.items()))
    print("Computations:")
    for name, fn in sorted(COMPUTATIONS.items()):
        print(f"  {name:24s} {first_line(fn)}")
    print("Runners:")
    print("  " + ", ".join(RUNNER_NAMES))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="qor", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_spec_args(p):
        p.add_argument("spec", help="Experiment spec YAML (or an experiment manifest <folder>.yaml).")
        p.add_argument("--set", nargs="+", metavar="KEY=VALUE",
                       help="Override params/grid (size=8) or sections (slurm.mem=32G).")

    from quantum_or_problems.solvers import SOLVERS

    p = sub.add_parser(
        "solve",
        help="Run one solver (algorithm) on one instance, against the optimum.",
        description="Run a solver on one instance and compare with the exact optimum. "
        "Everything after the solver name is the solver's own options "
        "(`qor solve <solver> --help`).",
    )
    p.add_argument("solver", choices=list(SOLVERS), help="Solver name.")
    p.add_argument("args", nargs=argparse.REMAINDER, help="Options of the solver.")
    p.set_defaults(fn=cmd_solve)

    p = sub.add_parser("run", help="Run locally (or as a SLURM array task).")
    add_spec_args(p)
    p.add_argument("--tag", default=None, help="Explicit run tag (default: SLURM job id or timestamp).")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("submit", help="Submit one SLURM array job per grid point.")
    add_spec_args(p)
    p.add_argument("--dry-run", action="store_true", help="Print sbatch scripts, submit nothing.")
    p.add_argument("--tag", help="Run tag shared by all points (default: timestamp).")
    p.add_argument("--env", default=".env", help="Env file with QOR_SLURM_* settings.")
    p.add_argument("--logs", default="logs", help="Logs/frozen-spec directory.")
    p.set_defaults(fn=cmd_submit)

    p = sub.add_parser("show", help="Print the resolved points of a spec.")
    add_spec_args(p)
    p.add_argument("--env", default=".env")
    p.set_defaults(fn=cmd_show)

    p = sub.add_parser(
        "merge", help="Merge shards of experiment folder(s) or of every experiment in results/<tag>."
    )
    p.add_argument("dirs", nargs="+")
    p.add_argument("--delete-shards", action="store_true")
    p.set_defaults(fn=cmd_merge)

    p = sub.add_parser("analyse", aliases=["analyze"], help="Standalone analyses (outside experiments).")
    analyses = p.add_subparsers(dest="analysis", required=True)
    from quantum_or_problems.problems.travelling_salesman.encodings import TSPEncoding

    p = analyses.add_parser(
        "influence",
        help="Fourier influence of TSP encodings on random instances / files.",
        description="Exact (fast Walsh-Hadamard, when 2^q fits in --max-memory-mb) and "
        "Monte-Carlo total/local influence, variance and spectral weights of each "
        "encoding's cost function, per instance. Prints the mean per size and encoding; "
        "--out writes one row per (instance, encoding), same columns as the experiment "
        "computation `influence` (read it with analysis.influence.read_influence). "
        "Needs the `influence` extra (pyfwht).",
    )
    p.add_argument("--sizes", type=int, nargs="+", metavar="N",
                   help="Numbers of cities of the random instances.")
    p.add_argument("--file", nargs="+", help="TSPLIB (.tsp) / JSON instance files.")
    p.add_argument("--encodings", nargs="+", default=["lehmer", "miller", "truncated_group"],
                   metavar="ENC",
                   help=f"Encodings, or `all` (default: lehmer miller truncated_group; "
                   f"available: {', '.join(TSPEncoding.available())}).")
    p.add_argument("--instances", type=int, default=25,
                   help="Random instances per size (default: 25).")
    p.add_argument("--seed", type=int, default=0,
                   help="Seed of the first random instance (as in experiment specs).")
    p.add_argument("--max-memory-mb", type=int, default=1024,
                   help="Exact values only when the 2^q transform fits (default: 1024); "
                   "the estimate is always computed.")
    p.add_argument("--max-qubits", type=int, default=24,
                   help="Exact values only up to this many qubits (default: 24: 2^q cost "
                   "evaluations); above, estimate only.")
    p.add_argument("--out", help="Output file (.parquet, .json or .csv); default: print only.")
    p.set_defaults(fn=cmd_analyse_influence)

    p = sub.add_parser("list", help="List builders, computations and runners.")
    p.set_defaults(fn=cmd_list)

    args = parser.parse_args(argv)
    from quantum_or_lib.utils.optional import MissingDependencyError

    from quantum_or_problems.experiments.registry import SpecError

    try:
        return args.fn(args)
    except (MissingDependencyError, SpecError) as exc:
        # Expected user-side problems: print the message, no traceback.
        print(f"qor {args.cmd}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
