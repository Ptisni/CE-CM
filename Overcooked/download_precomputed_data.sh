#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 0 && "$1" != --* ]]; then
    echo "Usage: ./download_precomputed_data.sh [--overwrite]"
    echo "This script downloads from https://huggingface.co/datasets/Ptisni/cecm_precompute"
    exit 2
fi

uv run python utils/download_artifact.py \
    --hf-dataset Ptisni/cecm_precompute \
    --target precompute \
    --required exp_policies \
    --required rollouts \
    --required diverse_rollouts \
    --required trees \
    --required plans \
    "$@"
