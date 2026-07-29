#!/bin/bash
set -euo pipefail

# Path to the folder containing the .txt files
LEVELS_DIR="generated_levels"

DIVS=(0.15 0.25 0.35 0.45 0.55 0.65 0.75)

# Loop over each .txt file in the directory
for div in "${DIVS[@]}"; do
    echo "Diversity parameter: $div"
    for filepath in "$LEVELS_DIR"/*.txt; do
        # Get the base filename without path or extension
        filename=$(basename "$filepath" .txt)

        # Run the Python script with the current ENV and diversity parameter
        echo "Running precompute_rollouts.py for ENV: $filename with diversity: $div"
        uv run precompute/precompute_rollouts.py --env "$filename" --num_samples 500 --diverse --diversity "$div"
    done
done
