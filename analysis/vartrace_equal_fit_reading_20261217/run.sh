#!/bin/sh
# Run from the repository root with Python 3.10+ and NumPy.
set -eu
dir=analysis/vartrace_equal_fit_reading_20261217
out=${1:-$dir/rerun}
python -IB "$dir/recompute.py" "$out"
echo "All three tables match."
