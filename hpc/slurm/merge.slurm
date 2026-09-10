#!/bin/bash

source venv_or_module_load_if_needed   # si besoin sur ton HPC

uv run python -c "
from quantum_or_lib.benchmarking import io
from quantum_or_lib.benchmarking.config import OutputFormat
import os

io.merge_shards(
    output_dir=os.environ['EXP_DIR'],
    uid=os.environ['RUN_TAG'],
    experiment_name=os.environ['EXPERIMENT_NAME'],
    n_shards=int(os.environ['N_SHARDS']),
    fmt=OutputFormat.PARQUET,
    delete_shards=True,
)
"