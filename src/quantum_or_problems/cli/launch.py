"""
quantum_or_problems/cli/launch.py

Turn a resolved spec point into an Experiment and run this process's shard.
"""

import os
import shutil
import subprocess

from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.experiments import Experiment, OutputFormat, ShardContext, sharding

from quantum_or_problems.experiments import build, get_computation, make_runner


def _git_commit(path: str) -> str | None:
    """Best-effort git commit (+ '-dirty') of the repo containing `path`."""
    if not shutil.which("git"):
        return None
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, timeout=5
        )
        if rev.returncode != 0:
            return None
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=path, capture_output=True, text=True, timeout=5,
        )
        return rev.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        return None


def build_experiment(point: dict, run_tag: str) -> Experiment:
    """
    Build the Experiment described by a resolved point.

    Args:
        point:   resolved spec point (see cli.spec.expand).
        run_tag: identifier shared by all shards.
    """
    params = point["params"]
    kwargs = build(point["builder"], params)
    computations = {
        name: get_computation(name)(params, **opts)
        for name, opts in point.get("computations", {}).items()
    }
    out = point["output"]
    return Experiment(
        **kwargs,
        runner=make_runner(point["runner"]),
        computations=computations,
        output_dir=out["dir"],
        output_format=OutputFormat(out["format"]),
        output_level=OutputLevel(out["level"]),
        experiment_name=point["name"],
        name_params=point.get("name_params"),
        run_tag=run_tag,
    )


def run_point(point: dict, spec_path: str | None = None, run_tag: str | None = None):
    """
    Run this process's shard of a resolved point.

    Shard identity comes from the SLURM array environment (or 0/1 locally).

    Returns:
        The DataFrame of run records produced by this shard.
    """
    shard = ShardContext.from_env(run_tag)
    experiment = build_experiment(point, shard.run_tag)

    import quantum_or_problems

    experiment.write_metadata(
        extra={
            "spec": point,
            "spec_file": os.path.abspath(spec_path) if spec_path else None,
            "problems_commit": _git_commit(os.path.dirname(quantum_or_problems.__file__)),
            "slurm_job": os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"),
        }
    )
    split = {
        "instance_runs": sharding.by_instance_run,
        "items": sharding.by_item,
    }.get((point.get("slurm") or {}).get("shards"), sharding.by_instance)
    items = split(experiment.all_work_items(), shard.shard_id, shard.n_shards)
    return experiment.run(
        work_items=items, shard_id=shard.shard_id, n_shards=shard.n_shards
    )
