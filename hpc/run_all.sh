#!/bin/bash
# Usage: CONFIG=path/to/config.sh ./hpc/run_all.sh

set -euo pipefail

CONFIG=${CONFIG:-hpc/config/tsp.sh}
source "$CONFIG"

mkdir -p logs experiments

ARRAY_JOB_ID=$(sbatch --parsable \
    --job-name="$JOB_NAME" \
    --output="logs/${JOB_NAME}/${JOB_NAME}_%A_%a.out" \
    --error="logs/${JOB_NAME}/${JOB_NAME}_%A_%a.err" \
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
    --export=ALL,CONFIG="$CONFIG" \
    hpc/slurm/submit.slurm)

echo "Array job: $ARRAY_JOB_ID (config: $CONFIG, $N_SHARDS shards)"