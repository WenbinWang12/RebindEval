#!/bin/bash
# VarTrace-v2 chain for one host class: smoke on this host -> (h200) register and gate MAIN once the h100 smoke has
# passed (or after 90 min without it: MAIN on h200 only) -> MAIN driver on this host.
# Usage: run_vt2_chain.sh <h200|h100>
R=/research/nfs_liu_1736/wang.21020/Muon_reasoning
HOST=$1
V=$R/scripts/rr_vartrace_v2_stability_20261025
B=$R/reports/RR_VARTRACE_V2_STAB_20261025
RUNS=$R/runs/rr_vartrace_v2_stab/130m
DATA=$R/data/rr_vartrace_v2_stab
SRC=$R/reports/RR_VARTRACE_V1_20261024/EXPECTED_SOURCES_130m.json
if [ "$HOST" = h100 ]; then PY=/local/scratch/wang.21020/Muon_reasoning/venv/bin/python; else PY=/local/scratch2/wang.21020/Muon_reasoning/venv/bin/python; fi
LOG=$B/LAUNCH_$HOST.log
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
mkdir -p $B $RUNS
cd $V
say() { echo "$(date '+%F %T') $*" >> $LOG; }
drive() { local C=$1/CAMPAIGN.json; $PY run_vt2.py --campaign $C --campaign-sha256 $(sha256sum $C | cut -d" " -f1) --host-class $HOST > $1/driver_$HOST.log 2>&1; }
SM=$B/smoke_$HOST
if [ ! -f $SM/SMOKE_SUMMARY.json ]; then
  [ -f $SM/CAMPAIGN.json ] || $PY prepare_vt2_campaign.py --phase SMOKE --hosts $HOST --smoke-tag $HOST --data-root $DATA \
      --source-manifest $SRC --report $SM --run-root $RUNS >> $LOG 2>&1 || { say "smoke prepare failed"; exit 1; }
  $PY gate_vt2.py --campaign $SM/CAMPAIGN.json --smoke-root $B >> $LOG 2>&1 || { say "smoke gate failed"; exit 1; }
  say "smoke started"
  drive $SM || { say "smoke driver failed"; exit 1; }
  $PY smoke_summary_vt.py --campaign $SM/CAMPAIGN.json >> $LOG 2>&1
fi
grep -q '"status": "pass"' $SM/SMOKE_SUMMARY.json || { say "smoke failed"; exit 1; }
say "smoke passed"
MAIN=$B/main
if [ "$HOST" = h200 ] && [ ! -f $MAIN/CAMPAIGN.json ]; then
  HOSTS=h200,h100
  for i in $(seq 90); do grep -qs '"status": "pass"' $B/smoke_h100/SMOKE_SUMMARY.json && break; sleep 60; done
  grep -qs '"status": "pass"' $B/smoke_h100/SMOKE_SUMMARY.json || { HOSTS=h200; say "no passing h100 smoke; MAIN on h200 only"; }
  $PY prepare_vt2_campaign.py --phase MAIN --hosts $HOSTS --data-root $DATA --source-manifest $SRC --report $MAIN \
      --run-root $RUNS >> $LOG 2>&1 || { say "MAIN prepare failed"; exit 1; }
  $PY gate_vt2.py --campaign $MAIN/CAMPAIGN.json --smoke-root $B >> $LOG 2>&1 || { say "MAIN gate failed"; exit 1; }
fi
until [ -f $MAIN/EXECUTION_GATE.json ]; do sleep 60; done
grep -q "\"$HOST\"" $MAIN/CAMPAIGN.json || { say "MAIN not registered for $HOST"; exit 0; }
say "MAIN started"
drive $MAIN || { say "MAIN driver failed"; exit 1; }
say "MAIN complete"
