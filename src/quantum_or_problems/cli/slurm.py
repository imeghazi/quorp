"""
quantum_or_problems/cli/slurm.py

SLURM submission without shell scripts: the sbatch script is rendered in
Python and piped to `sbatch --parsable`.

Where options come from (later wins):
    1. QOR_SLURM_<OPTION> environment variables, typically from a git-ignored
       .env file (private / site-specific: partition, account, mail...):
           QOR_SLURM_PARTITION=cpu-dedicated   ->  --partition=cpu-dedicated
           QOR_SLURM_MAIL_USER=me@lab.fr       ->  --mail-user=me@lab.fr
    2. the spec's `slurm:` section (resources: time, cpus, mem...).

Special `slurm:` keys (not passed to sbatch):
    shards:  number of array tasks; an int or a params key name
             (default: "instances", i.e. one task per instance), or
             "instance_runs": one task per (instance, run), i.e. one seed of
             one instance with all its algorithms (instances x runs tasks),
             or "items": one task per (instance, algorithm, run), the
             shortest tasks (instances x runs x algorithms tasks).
    max_concurrent: at most this many tasks of the array run at once
             (--array=0-(n-1)%N); default: no limit.
    command: how to invoke the CLI on the node (default: "uv run qor").
    setup:   extra shell lines run before the command (module load ...).
"""

import os
import shlex
import subprocess
import sys

from quantum_or_problems.cli.spec import dump_point, point_label
from quantum_or_problems.experiments.registry import SpecError

ENV_PREFIX = "QOR_SLURM_"
SPECIAL_KEYS = {"shards", "command", "setup", "max_concurrent"}
ALIASES = {"cpus": "cpus-per-task"}


def load_env(path: str = ".env") -> None:
    """Load a .env file into os.environ (existing variables win)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        if os.path.exists(path):
            print(f"Warning: python-dotenv not installed, {path} ignored.", file=sys.stderr)
        return
    load_dotenv(path, override=False)


def sbatch_options(point: dict) -> dict:
    """Merged sbatch options for a point: .env/env defaults, then spec."""
    opts = {}
    for key, value in os.environ.items():
        if key.startswith(ENV_PREFIX) and value:
            opts[key[len(ENV_PREFIX):].lower().replace("_", "-")] = value
    for key, value in (point.get("slurm") or {}).items():
        if key in SPECIAL_KEYS or value is None:
            continue
        if key == "time" and isinstance(value, dict):
            value = time_for_size(value, point.get("params", {}).get("size"))
        key = ALIASES.get(key, key.replace("_", "-"))
        opts[key] = value
    return opts


def time_for_size(table: dict, size) -> str:
    """
    Walltime of a point from a `slurm.time` table {max size: time}: the
    time of the smallest key >= size, so sizes up to that key get it.

        slurm:
          time: {12: "2:00:00", 22: "12:00:00", 42: "48:00:00"}

    gives 2 h to sizes <= 12, 12 h to 13..22, 48 h to 23..42.

    Raises:
        SpecError: if the point has no size, or the size exceeds every key.
    """
    if size is None:
        raise SpecError("slurm.time given by size, but the point has no params.size.")
    try:
        keys = sorted(int(k) for k in table)
    except (TypeError, ValueError):
        raise SpecError(f"slurm.time table keys must be sizes, got {list(table)}.") from None
    for k in keys:
        if size <= k:
            return table[k] if k in table else table[str(k)]
    raise SpecError(f"slurm.time has no entry for size {size} (largest: {keys[-1]}).")


def n_shards(point: dict) -> int:
    """Number of array tasks for a point."""
    shards = (point.get("slurm") or {}).get("shards", "instances")
    if shards == "instance_runs":
        params = point["params"]
        for key in ("instances", "runs"):
            if params.get(key) is None:
                raise SpecError(f"slurm.shards: instance_runs needs params.{key}.")
        return max(1, params["instances"] * params["runs"])
    if shards == "items":
        params = point["params"]
        for key in ("instances", "runs"):
            if params.get(key) is None:
                raise SpecError(f"slurm.shards: items needs params.{key}.")
        # Building the point only makes the algorithm configs (cheap).
        from quantum_or_problems.experiments import build

        n_algos = len(build(point["builder"], params)["algorithms"])
        return max(1, params["instances"] * params["runs"] * n_algos)
    if isinstance(shards, str):
        if point["params"].get(shards) is None:
            raise SpecError(
                f"slurm.shards refers to params.{shards}, which is missing or empty."
            )
        shards = point["params"][shards]
    if not isinstance(shards, int) or isinstance(shards, bool):
        raise SpecError(f"slurm.shards must be an integer, got {shards!r}.")
    return max(1, shards)


def render(
    point: dict, spec_file: str, workdir: str, run_tag: str, logs_dir: str = "logs"
) -> str:
    """
    Render the sbatch script for one resolved point.

    Args:
        point:     resolved spec point.
        spec_file: frozen point spec the job will run.
        workdir:   directory the job runs in (repo root).
        run_tag:   tag shared by every point of this submission; exported as
                   QOR_RUN_TAG so all of them write under results/<run_tag>/.
        logs_dir:  base directory for SLURM stdout/stderr.
    """
    name = point_label(point)
    slurm = point.get("slurm") or {}
    log_dir = os.path.join(logs_dir, run_tag, name)
    n = n_shards(point)
    opts = {
        "job-name": name,
        "output": os.path.join(log_dir, "%A_%a.out"),
        "error": os.path.join(log_dir, "%A_%a.err"),
        "array": f"0-{n - 1}"
        + (f"%{slurm['max_concurrent']}" if slurm.get("max_concurrent") else ""),
        "nodes": 1,
        "ntasks": 1,
        **sbatch_options(point),
    }
    lines = ["#!/bin/bash"]
    lines += [f"#SBATCH --{k}={v}" for k, v in opts.items()]
    lines += [
        "",
        "set -euo pipefail",
        f"cd {shlex.quote(workdir)}",
        'export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"',
        f"export QOR_RUN_TAG={shlex.quote(run_tag)}",
    ]
    setup = slurm.get("setup")
    if setup:
        lines += setup if isinstance(setup, list) else [setup]
    command = slurm.get("command", "uv run qor")
    lines.append(f"{command} run {shlex.quote(spec_file)}")
    return "\n".join(lines) + "\n"


def submit(
    point: dict,
    workdir: str,
    run_tag: str,
    logs_dir: str = "logs",
    dry_run: bool = False,
) -> str | None:
    """
    Freeze a point's spec, render its sbatch script and submit it.

    The frozen spec and the script are written to
    {logs_dir}/{run_tag}/{point label}/, so a queued job is unaffected by
    later edits to the source spec.

    Args:
        point:    resolved spec point.
        workdir:  repo root the job runs in.
        run_tag:  tag shared by every point of this submission.
        logs_dir: base logs directory.
        dry_run:  print the script instead of submitting.

    Returns:
        The SLURM job id, or None on dry run.
    """
    label = point_label(point)
    log_dir = os.path.join(workdir, logs_dir, run_tag, label)
    spec_file = os.path.join(log_dir, "spec.yaml")
    script = render(point, spec_file, workdir, run_tag, logs_dir)

    if dry_run:
        print(f"# --- {label} ({n_shards(point)} shards) ---")
        print(script)
        return None

    dump_point(point, spec_file)
    with open(os.path.join(log_dir, "job.sbatch"), "w", encoding="utf-8") as f:
        f.write(script)
    res = subprocess.run(
        ["sbatch", "--parsable"], input=script, text=True, capture_output=True
    )
    if res.returncode != 0:
        raise RuntimeError(f"sbatch failed for {label}: {res.stderr.strip()}")
    job_id = res.stdout.strip().split(";")[0]
    print(
        f"Submitted {label}: job {job_id} "
        f"({n_shards(point)} shards, spec {spec_file})"
    )
    return job_id
