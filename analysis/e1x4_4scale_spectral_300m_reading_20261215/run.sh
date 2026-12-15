#!/bin/sh
# iGSM 300M spectral arms after four epochs. Uses the curves of the 300M repetition reading. Run from the repository root.
set -e
B=analysis/e1x4_4scale_reading_20261206
O=analysis/e1x4_4scale_spectral_300m_reading_20261215
OUT=${1:-$O/rerun}; mkdir -p $OUT
T=$(mktemp -d)
for n in 300m_e1x4 300m_e1long 300m_x1_selected; do
  python -I -c "import gzip,shutil,sys; shutil.copyfileobj(gzip.open(sys.argv[1]), open(sys.argv[2], 'wb'))" \
    $B/curves/${n}_curves_long.csv.gz $T/${n}_curves_long.csv
done
python -I tools/analysis/e1x4_4scale_spectral_analyze.py --scale 300m --base tools/analysis/e1x4_4scale_analyze.py \
  --x4 $T/300m_e1x4_curves_long.csv --x2 $T/300m_e1long_curves_long.csv --x1 $T/300m_x1_selected_curves_long.csv \
  --registered $B/E1X4_4SCALE_RESULTS.json \
  --x4-spectral $O/curves/300m_spectral_x4_curves_long.csv --spectral-campaign $O/curves/300m_spectral_x4_CAMPAIGN_merged.json \
  --x1-spectral $O/curves/300m_spectral_x1_curves_long.csv --x1-spectral-cells $O/curves/300m_spectral_x1_cells.json --out $OUT
rm -r $T
