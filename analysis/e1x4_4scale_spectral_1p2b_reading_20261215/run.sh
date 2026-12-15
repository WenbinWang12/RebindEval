#!/bin/sh
# iGSM 1.2B spectral arms after four epochs. Needs the repetition reading of the same scale. Run from the repository root.
set -e
B=analysis/e1x4_4scale_reading_1p2b_20261215
O=analysis/e1x4_4scale_spectral_1p2b_reading_20261215
OUT=${1:-$O/rerun}; mkdir -p $OUT
python -I tools/analysis/e1x4_4scale_spectral_analyze.py --scale 1.2b --base tools/analysis/e1x4_4scale_analyze.py \
  --x4 $B/curves/1.2b_e1x4_curves_long.csv --x2 $B/curves/1.2b_e1long_curves_long.csv \
  --x1 $B/curves/1.2b_x1_final_units_as_curves.csv --registered $B/E1X4_4SCALE_RESULTS.json \
  --x4-spectral $O/curves/1.2b_spectral_x4_curves_long.csv --spectral-campaign $O/curves/1.2b_spectral_x4_CAMPAIGN_merged.json \
  --x1-spectral $O/curves/1.2b_spectral_x1_curves_long.csv --x1-spectral-cells $O/curves/1.2b_spectral_x1_cells.json --out $OUT
