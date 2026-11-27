#!/bin/bash
# A800: after the full iGSM 1.2B E1 analysis (curves complete), G2 at matched fit over the E1 blocks (scale_matched.py).
R=/home/wenbin/Muon_reasoning
V=$R/scripts/rr_surface_v5_scale_20261024
G=$R/reports/RR_SURFACE_V5_SCALE_20261024/1.2b
until grep -qE "E1_ANALYSIS written|analysis waiter stopped" $G/LAUNCH.log; do sleep 120; done
grep -q "E1_ANALYSIS written" $G/LAUNCH.log || exit 1
cd /tmp
/home/wenbin/Muon_reasoning/venv/bin/python -I $V/scale_matched.py --campaign $G/lr/CAMPAIGN.json --campaign $G/lr_ext/CAMPAIGN.json \
    --campaign $G/e1/CAMPAIGN.json --curves $G/E1_ANALYSIS/curves/curves_long.csv --decision $G/decision/LR_DECISION.json \
    --out $G/E1_ANALYSIS/MATCHED > $G/E1_ANALYSIS/MATCHED.log 2>&1
rc=$?
echo "$(date '+%F %T') E1_ANALYSIS/MATCHED written (rc $rc)" >> $G/LAUNCH.log
