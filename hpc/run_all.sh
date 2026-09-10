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

# EXP_DIR="./experiments/${ARRAY_JOB_ID}_tsp_n${SIZE}"

# echo "Submitting merge job (waits for all shards via --dependency=afterok)..."

# sbatch \
#     --job-name="${JOB_NAME}_merge" \
#     --output="logs/${JOB_NAME}_merge_%j.out" \
#     --error="logs/${JOB_NAME}_merge_%j.err" \
#     --time=00:30:00 \
#     --partition="$PARTITION" \
#     --account="$ACCOUNT" \
#     --dependency=afterok:"$ARRAY_JOB_ID" \
#     --export=ALL,RUN_TAG="$ARRAY_JOB_ID",EXPERIMENT_NAME="tsp_n${SIZE}",EXP_DIR="$EXP_DIR",N_SHARDS="$N_SHARDS" \
#     hpc/slurm/merge.slurm

# echo "Submitted. Merge will run automatically once all $N_SHARDS shards finish."