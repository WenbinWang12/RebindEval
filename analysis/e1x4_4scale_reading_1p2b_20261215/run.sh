#!/bin/sh
# iGSM 1.2B after 1, 2 and 4 epochs, Muon against AdamW. Run from the repository root.
set -e
O=analysis/e1x4_4scale_reading_1p2b_20261215
OUT=${1:-$O/rerun}; mkdir -p $OUT
python -I tools/analysis/e1x4_4scale_analyze.py --scale 1.2b --x4 $O/curves/1.2b_e1x4_curves_long.csv \
  --x2 $O/curves/1.2b_e1long_curves_long.csv --x1 $O/curves/1.2b_x1_final_units_as_curves.csv --out $OUT
