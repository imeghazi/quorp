#!/bin/bash
# Usage: CONFIG=path/to/config.sh ./hpc/run_all.sh
set -euo pipefail

CONFIG=${CONFIG:-hpc/config/tsp.sh}
source "$CONFIG"

for SIZE in $SIZES; do
    mkdir -p "logs/${JOB_NAME}_n${SIZE}"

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
        --array="0-$((N_SHARDS - 1))" \
        --partition="$PARTITION" \
        --account="$ACCOUNT" \
        --mail-user="$MAIL_USER" \
        --mail-type="$MAIL_TYPE" \
        --export=ALL,CONFIG="$CONFIG",SIZE="$SIZE" \
        hpc/slurm/submit.slurm)

    echo "Array job: $ARRAY_JOB_ID (config: $CONFIG, size: $SIZE, $N_SHARDS shards)"
done