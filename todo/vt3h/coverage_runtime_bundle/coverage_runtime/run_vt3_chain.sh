#!/bin/bash
# VarTrace-v3 chain for one host class. h200: smoke of the v3 data on this host -> register MAIN on h200 and h100 and
# gate it -> MAIN driver. The h100 trainer evidence is the passing h100 smoke of the identical trainer (same SHA) from
# the v2 campaign (2026-10-25), copied with a note; the v3 data path is smoke-tested on h200. h100: wait for the MAIN
# gate -> MAIN driver (it claims GPUs only when they are idle).
# Usage: run_vt3_chain.sh <h200|h100>
R=/research/nfs_liu_1736/wang.21020/Muon_reasoning
HOST=$1
V=$R/scripts/rr_vartrace_v3_coverage_20261026
B=$R/reports/RR_VARTRACE_V3_COV_20261026
V2B=$R/reports/RR_VARTRACE_V2_STAB_20261025
RUNS=$R/runs/rr_vartrace_v3_cov/130m
DATA=$R/data/rr_vartrace_v3_cov
SRC=$R/reports/RR_VARTRACE_V1_20261024/EXPECTED_SOURCES_130m.json
if [ "$HOST" = h100 ]; then PY=/local/scratch/wang.21020/Muon_reasoning/venv/bin/python; else PY=/local/scratch2/wang.21020/Muon_reasoning/venv/bin/python; fi
LOG=$B/LAUNCH_$HOST.log
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
mkdir -p $B $RUNS
cd $V
say() { echo "$(date '+%F %T') $*" >> $LOG; }
drive() { local C=$1/CAMPAIGN.json; $PY run_vt2.py --campaign $C --campaign-sha256 $(sha256sum $C | cut -d" " -f1) --host-class $HOST > $1/driver_$HOST.log 2>&1; }
MAIN=$B/main
if [ "$HOST" = h200 ]; then
  SM=$B/smoke_h200
  if [ ! -f $SM/SMOKE_SUMMARY.json ]; then
    [ -f $SM/CAMPAIGN.json ] || $PY prepare_vt3_campaign.py --phase SMOKE --hosts h200 --smoke-tag h200 --data-root $DATA \
        --source-manifest $SRC --report $SM --run-root $RUNS >> $LOG 2>&1 || { say "smoke prepare failed"; exit 1; }
    $PY gate_vt2.py --campaign $SM/CAMPAIGN.json --smoke-root $B >> $LOG 2>&1 || { say "smoke gate failed"; exit 1; }
    say "smoke started"
    drive $SM || { say "smoke driver failed"; exit 1; }
    $PY smoke_summary_vt.py --campaign $SM/CAMPAIGN.json >> $LOG 2>&1
  fi
  grep -q '"status": "pass"' $SM/SMOKE_SUMMARY.json || { say "smoke failed"; exit 1; }
  say "smoke passed"
  if [ ! -f $MAIN/CAMPAIGN.json ]; then
    mkdir -p $B/smoke_h100_v2trainer
    cp $V2B/smoke_h100/SMOKE_SUMMARY.json $B/smoke_h100_v2trainer/SMOKE_SUMMARY.json
    echo "Copy of $V2B/smoke_h100/SMOKE_SUMMARY.json: passing h100 smoke (2026-10-25) of the trainer with the same SHA as $V/train_surface.py; the v3 data path is smoke-tested on h200 ($SM)." > $B/smoke_h100_v2trainer/NOTE.txt
    $PY prepare_vt3_campaign.py --phase MAIN --hosts h200,h100 --data-root $DATA --source-manifest $SRC --report $MAIN \
        --run-root $RUNS >> $LOG 2>&1 || { say "MAIN prepare failed"; exit 1; }
    $PY gate_vt2.py --campaign $MAIN/CAMPAIGN.json --smoke-root $B >> $LOG 2>&1 || { say "MAIN gate failed"; exit 1; }
  fi
fi
until [ -f $MAIN/EXECUTION_GATE.json ]; do sleep 60; done
grep -q "\"$HOST\"" $MAIN/CAMPAIGN.json || { say "MAIN not registered for $HOST"; exit 0; }
say "MAIN started"
drive $MAIN || { say "MAIN driver failed"; exit 1; }
say "MAIN complete"
