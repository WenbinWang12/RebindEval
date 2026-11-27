#!/bin/bash
# A800: E1 analysis of the iGSM 1.2B scale study, once after E1 (final step only) and again after the curve lanes
# (adds the AUC). Same statistics as the VarTrace E1 analysis.
R=/home/wenbin/Muon_reasoning
V=$R/scripts/rr_surface_v5_scale_20261024
G=$R/reports/RR_SURFACE_V5_SCALE_20261024/1.2b
PY=/home/wenbin/Muon_reasoning/venv/bin/python
C="--campaign $G/lr/CAMPAIGN.json --campaign $G/lr_ext/CAMPAIGN.json --campaign $G/e1/CAMPAIGN.json"
run() {   # out dir
  $PY -I $V/analyze_e1.py $C --out $1/curves > $1.log 2>&1 && \
  $PY -I $V/scale_e1_analyze.py $C --curves $1/curves/curves_long.csv --decision $G/decision/LR_DECISION.json \
      --out $1 >> $1.log 2>&1
}
cd /tmp
for stage in "E1 training and final-step scoring complete:E1_ANALYSIS_FINALSTEP" "curves complete:E1_ANALYSIS"; do
  key=${stage%%:*}; out=${stage##*:}
  until grep -qE "$key|E1 driver failed|curve scoring failed" $G/LAUNCH.log; do sleep 120; done
  grep -q "$key" $G/LAUNCH.log || { echo "$(date '+%F %T') analysis waiter stopped: chain reported a failure" >> $G/LAUNCH.log; exit 1; }
  run $G/$out; rc=$?
  echo "$(date '+%F %T') $out written (rc $rc)" >> $G/LAUNCH.log
done
