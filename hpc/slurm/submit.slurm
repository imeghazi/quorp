#!/bin/bash

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

source "$CONFIG"

INSTANCES="${INSTANCES_OVERRIDE:-$INSTANCES}"
RUNS="${RUNS_OVERRIDE:-$RUNS}"
ITERS="${ITERS_OVERRIDE:-$ITERS}"
SHOTS="${SHOTS_OVERRIDE:-$SHOTS}"
ROUNDS="${ROUNDS_OVERRIDE:-$ROUNDS}"
TOL="${TOL_OVERRIDE:-$TOL}"
PATIENCE="${PATIENCE_OVERRIDE:-$PATIENCE}"

EXP_DIR="./experiments/"
mkdir -p "$EXP_DIR"

uv run scripts/bench_ifvqe.py \
    --size "$SIZE" \
    --instances "$INSTANCES" \
    --runs "$RUNS" \
    --iters "$ITERS" \
    --shots "$SHOTS" \
    --rounds "$ROUNDS" \
    --tol "$TOL" \
    --patience "$PATIENCE" \
    --max-threads "$SLURM_CPUS_PER_TASK" \
    --output compact \
    --output-dir "$EXP_DIR" \
    --influence