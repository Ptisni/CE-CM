#!/bin/bash

# Name of the Python file to run
python_file="main.py"

# Loop to run the Python file 9 times
for i in {1..20}
do
    echo "Running iteration $i..."
    python3 $python_file
done

echo "All 20 runs completed."
