#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 0 && "$1" != --* ]]; then
    echo "Usage: ./download_trajectories.sh [--overwrite]"
    echo "This script downloads from https://huggingface.co/datasets/Ptisni/overcooked_macro_trajectories"
    exit 2
fi

uv run python utils/download_artifact.py \
    --hf-dataset Ptisni/overcooked_macro_trajectories \
    --target macro_trajectories \
    --required human_macro_trajectory_dataset.npy \
    "$@"
