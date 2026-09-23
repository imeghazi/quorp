#!/bin/bash
set -euo pipefail

CONFIG=${CONFIG:-hpc/config/tsp.sh}
source "$CONFIG"

for SIZE in $SIZES; do
    mkdir -p "logs/${JOB_NAME}_n${SIZE}"

    CUR_INSTANCES="${INSTANCES_BY_SIZE[$SIZE]:-$INSTANCES}"
    CUR_RUNS="${RUNS_BY_SIZE[$SIZE]:-$RUNS}"
    CUR_ITERS="${ITERS_BY_SIZE[$SIZE]:-$ITERS}"
    CUR_SHOTS="${SHOTS_BY_SIZE[$SIZE]:-$SHOTS}"
    CUR_ROUNDS="${ROUNDS_BY_SIZE[$SIZE]:-$ROUNDS}"
    CUR_TOL="${TOL_BY_SIZE[$SIZE]:-$TOL}"
    CUR_PATIENCE="${PATIENCE_BY_SIZE[$SIZE]:-$PATIENCE}"

    CURRENT_JOB="${JOB_NAME}_n${SIZE}"
    ARRAY_JOB_ID=$(sbatch --parsable \
        --job-name="${CURRENT_JOB}" \
        --output="logs/${JOB_NAME}_n${SIZE}/${JOB_NAME}_n${SIZE}_%A_%a.out" \
        --error="logs/${JOB_NAME}_n${SIZE}/${JOB_NAME}_n${SIZE}_%A_%a.err" \
        --time="$TIME" \
        --nodes=1 \
        --ntasks=1 \
        --cpus-per-task="$CPUS_PER_TASK" \
        --mem="$MEM" \
        --array="0-$((CUR_INSTANCES - 1))" \
        --partition="$PARTITION" \
        --account="$ACCOUNT" \
        --mail-user="$MAIL_USER" \
        --mail-type="$MAIL_TYPE" \
        --export=ALL,CONFIG="$CONFIG",SIZE="$SIZE",\
INSTANCES_OVERRIDE="$CUR_INSTANCES",\
RUNS_OVERRIDE="$CUR_RUNS",\
ITERS_OVERRIDE="$CUR_ITERS",\
SHOTS_OVERRIDE="$CUR_SHOTS",\
ROUNDS_OVERRIDE="$CUR_ROUNDS",\
TOL_OVERRIDE="$CUR_TOL",\
PATIENCE_OVERRIDE="$CUR_PATIENCE" \
        hpc/slurm/submit.slurm)

    echo "Array job: $ARRAY_JOB_ID (config: $CONFIG, size: $SIZE, iters=$CUR_ITERS, shots=$CUR_SHOTS, $CUR_INSTANCES shards)"
done