#!/bin/sh
# iGSM spectral arms at 300M, 520M and 1.2B: most frequent tier, then all tiers. Run from the repository root.
set -e
O=analysis/e4f_igsm_spectral_reading_20261215
C=$O/curves
OUT=${1:-$O/rerun}; mkdir -p $OUT
ARGS="--decision 300m=$O/decisions/300m.json --decision 520m=$O/decisions/520m.json --decision 1.2b=$O/decisions/1.2b.json
 --curves $C/300m_520m_curves_long.csv.gz --curves $C/520m_refs_k2_curves_long.csv
 --curves $C/300m_spectral_curves_long.csv --curves $C/300m_spectral_A_p1_curves_long.csv
 --curves $C/1p2b_curves_long.csv.gz --curves $C/1p2b_refs_k0o22_k2o22_curves_long.csv
 --curves $C/1p2b_spectral_lr_k0o22_curves_long.csv --curves $C/1p2b_spectral_p0_k0o22_curves_long.csv
 --drop 520m/components/k2-o21@300m_520m_curves_long.csv.gz"
python -I tools/analysis/e4f_igsm_spectral_read.py --out $OUT $ARGS
python -I tools/analysis/e4f_igsm_spectral_read.py --out $OUT --level all $ARGS
