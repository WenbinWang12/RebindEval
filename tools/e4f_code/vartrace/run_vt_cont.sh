#!/bin/bash
# Continuation of run_vt.sh after the LR grid (replaces its decision stage): wait for the LR driver, decide with the
# amended gate (select_lr_vt.py), one extension round if a best point sits at a grid end, then the E1 blocks.
# Usage: run_vt_cont.sh <size> <host> <microbatch> <fp32|tf32>
R=/home/wenbin/Muon_reasoning
SIZE=$1; HOST=$2; MB=$3; PREC=$4
V=$R/scripts/rr_vartrace_v1_20261024
B=$R/reports/RR_VARTRACE_V1_20261024/$SIZE
RUNS=$R/runs/rr_vartrace_v1/$SIZE
DATA=$R/data/rr_vartrace_v1_E1
SRC=$R/reports/RR_VARTRACE_V1_20261024/EXPECTED_SOURCES_${SIZE}.json
PY=/home/wenbin/Muon_reasoning/venv/bin/python
LOG=$B/LAUNCH.log
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
cd $V
say() { echo "$(date '+%F %T') $*" >> $LOG; }
drive() { local C=$1/CAMPAIGN.json; $PY run_e1.py --campaign $C --campaign-sha256 $(sha256sum $C | cut -d" " -f1) --host-class $HOST > $1/driver.log 2>&1; }
prepare() {
  local D=$1; shift
  [ -f $D/CAMPAIGN.json ] || $PY prepare_vt_campaign.py --size $SIZE --host $HOST --microbatch $MB --matmul-precision $PREC \
      --data-root $DATA --source-manifest $SRC --report $D --run-root $RUNS "$@" >> $LOG 2>&1 || { say "prepare failed: $D"; exit 1; }
  $PY gate_vt.py --campaign $D/CAMPAIGN.json --smoke-root $B >> $LOG 2>&1 || { say "gate failed: $D"; exit 1; }
}
until grep -qE '"status": "(complete|failed)"' $B/lr/RUN_STATE_$HOST.json 2>/dev/null; do sleep 60; done
grep -q '"status": "complete"' $B/lr/RUN_STATE_$HOST.json || { say "LR driver failed"; exit 1; }
say "LR grid complete; deciding with the amended gate (select_lr_vt.py)"
CAMPS="--campaign $B/lr/CAMPAIGN.json"
$PY -I select_lr_vt.py $CAMPS --s-root $B/lr/S --out $B/decision >> $LOG 2>&1
EXT=$($PY -c "import json; d=json.load(open('$B/decision/LR_DECISION.json'))['decision']; print(','.join('%s:%g' % (k, v['extend_lr']) for k, v in sorted(d.items()) if v['extend']))")
if [ -n "$EXT" ]; then
  say "LR extension: $EXT"
  prepare $B/lr_ext --phase LR --extend "$EXT"
  drive $B/lr_ext || { say "LR extension driver failed"; exit 1; }
  mkdir -p $B/lr/S && cp -rn $B/lr_ext/S/* $B/lr/S/ 2>/dev/null
  CAMPS="$CAMPS --campaign $B/lr_ext/CAMPAIGN.json"
  $PY -I select_lr_vt.py $CAMPS --s-root $B/lr/S --out $B/decision >> $LOG 2>&1
fi
grep -q '"complete": true' $B/decision/LR_DECISION.json || { say "LR decision incomplete"; exit 1; }
say "LR decision final"
prepare $B/e1 --phase E1 --decision $B/decision/LR_DECISION.json
say "E1 started"
drive $B/e1 || { say "E1 driver failed"; exit 1; }
say "E1 complete"
