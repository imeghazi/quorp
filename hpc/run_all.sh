#!/bin/bash
# Usage: CONFIG=path/to/config.sh ./hpc/run_all.sh

set -euo pipefail

CONFIG=${CONFIG:-hpc/config/tsp_n16.sh}
source $CONFIG

mkdir -p logs

ARRAY_JOB_ID=$(sbatch --parsable \
    --job-name=$JOB_NAME \
    --output=logs/${JOB_NAME}_%A_%a.out \
    --error=logs/${JOB_NAME}_%A_%a.err \
    --time=$TIME \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task=$CPUS_PER_TASK \
    --mem=$MEM \
    --array=$ARRAY \
    --partition=$PARTITION \
    --account=$ACCOUNT \
    --mail-user=$MAIL_USER \
    --mail-type=$MAIL_TYPE \
    --export=ALL,CONFIG=$CONFIG \
    submit.slurm)

echo "Array job: $ARRAY_JOB_ID (config: $CONFIG)"
echo "Waiting for all shards to complete..."

# srun --dependency=afterok:$ARRAY_JOB_ID --partition=$PARTITION --account=$ACCOUNT true

# EXP_DIR=./experiments/${ARRAY_JOB_ID}

# echo "All shards done, merging..."
# uv run scripts/merge_tsp.py --run-id $ARRAY_JOB_ID --output-dir $EXP_DIR --delete-shards