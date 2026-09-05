#!/bin/bash

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

source $CONFIG

EXP_DIR=./experiments/${SLURM_ARRAY_JOB_ID}_tsp_n${SIZE}
mkdir -p $EXP_DIR
mkdir -p logs

uv run scripts/benchmark_tsp.py \
    --size $SIZE \
    --instances $INSTANCES \
    --runs $RUNS \
    --iters $ITERS \
    --shots $SHOTS \
    --max-threads $SLURM_CPUS_PER_TASK \
    --output compact \
    --output-dir $EXP_DIR