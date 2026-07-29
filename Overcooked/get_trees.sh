#!/bin/bash
set -euo pipefail

# Path to the folder containing the .txt files
LEVELS_DIR="generated_levels"

# Loop over each .txt file in the directory
for filepath in "$LEVELS_DIR"/*.txt; do
    # Get the base filename without path or extension
    filename=$(basename "$filepath" .txt)

    # Run the Python script with the current ENV
    echo "Running precompute_trees.py for ENV: $filename"
    uv run precompute/precompute_trees.py --env "$filename" --num_samples 500 --depth 2
done
