#!/bin/bash
# Wait for the registered smoke, summarize it, then register and run the 4-cell pilot
# (300M, world 0, anchor_unc, both sources, both optimizers) per DESIGN_VT3H_20261203.json.
set -e
R=/home/wenbin/Muon_reasoning
PY=$R/venv/bin/python
D=$R/scripts/rr_vartrace_v3_harder_20261203
BASE=$R/reports/RR_VT3H_20261203
SM=$BASE/smoke_a100
cd $D
# 1. drive the smoke, then wait for both of its cells
[ -f $SM/EXECUTION_GATE.json ] || $PY gate_vt2.py --campaign $SM/CAMPAIGN.json --smoke-root $BASE
SMSHA=$(sha256sum $SM/CAMPAIGN.json | cut -d' ' -f1)
$PY run_vt2.py --campaign $SM/CAMPAIGN.json --campaign-sha256 "$SMSHA" --host-class a100   > $SM/driver_a100.log 2>&1
while :; do
  n=$(grep -l '"status": "complete"' $SM/workers/*/STATUS.json 2>/dev/null | wc -l)
  f=$(grep -l '"status": "failed"' $SM/workers/*/STATUS.json 2>/dev/null | wc -l)
  [ "$f" -gt 0 ] && { echo "smoke cell failed"; exit 1; }
  [ "$n" -ge 2 ] && break
  sleep 60
done
$PY smoke_summary_vt.py --campaign $SM/CAMPAIGN.json
grep -q '"status": "pass"' $SM/SMOKE_SUMMARY.json || { echo "smoke summary not pass"; exit 1; }
echo "smoke passed"
# 2. register + run the pilot, one campaign per source
for s in A M; do
  OUT=$BASE/pilot_main_$s
  if [ ! -f $OUT/CAMPAIGN.json ]; then
    $PY -I prepare_vt3h_campaign.py --task vt3 --size 300m --phase PILOT \
      --design $BASE/DESIGN_VT3H_20261203.json --root $R --code-dir $D \
      --data $R/data/rr_vartrace_v3_harder_d69 \
      --source-manifest $R/reports/RR_VARTRACE_V1_20261024/EXPECTED_SOURCES_300m.json \
      --report $OUT --run-root $R/runs/rr_vt3h/300m --host-class a100 --hostname alibaba-10 \
      --gpus 4,5,6,7 --python $PY --microbatch 16 --sources $s
  fi
  [ -f $OUT/EXECUTION_GATE.json ] || $PY gate_vt2.py --campaign $OUT/CAMPAIGN.json --smoke-root $BASE
  SHA=$(sha256sum $OUT/CAMPAIGN.json | cut -d' ' -f1)
  $PY run_vt2.py --campaign $OUT/CAMPAIGN.json --campaign-sha256 "$SHA" --host-class a100 \
    > $OUT/driver_a100.log 2>&1
  echo "pilot source $s complete"
done
echo "PILOT DONE -- read it blind:"
echo "  $PY -I $D/pilot_calibrate.py --read mean $BASE/pilot_main_A $BASE/pilot_main_M"
