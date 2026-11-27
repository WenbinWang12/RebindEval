#!/bin/bash
# VarTrace 130m E1 phase on OSU H200 GPUs 4-7 (idle cards only; the LR grid ran on the A800s): smoke on h200, then
# wait for the LR decision (selected on the A800 with select_lr_vt.py and copied here), then the E1 blocks.
R=/home/wenbin/Muon_reasoning
SIZE=130m; HOST=h200; MB=64; PREC=fp32
V=$R/scripts/rr_vartrace_v1_20261024
B=$R/reports/RR_VARTRACE_V1_20261024/$SIZE
RUNS=$R/runs/rr_vartrace_v1/$SIZE
DATA=$R/data/rr_vartrace_v1_E1_osu
SRC=$R/reports/RR_VARTRACE_V1_20261024/EXPECTED_SOURCES_${SIZE}.json
PY=/local/scratch2/wang.21020/Muon_reasoning/venv/bin/python
LOG=$B/LAUNCH_osu.log
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
mkdir -p $B $RUNS
cd $V
say() { echo "$(date '+%F %T') $*" >> $LOG; }
drive() { local C=$1/CAMPAIGN.json; $PY run_e1.py --campaign $C --campaign-sha256 $(sha256sum $C | cut -d" " -f1) --host-class $HOST > $1/driver.log 2>&1; }
prepare() {
  local D=$1; shift
  [ -f $D/CAMPAIGN.json ] || $PY prepare_vt_campaign.py --size $SIZE --host $HOST --microbatch $MB --matmul-precision $PREC \
      --wandb-mode online --data-root $DATA --source-manifest $SRC --report $D --run-root $RUNS "$@" >> $LOG 2>&1 || { say "prepare failed: $D"; exit 1; }
  $PY gate_vt.py --campaign $D/CAMPAIGN.json --smoke-root $B >> $LOG 2>&1 || { say "gate failed: $D"; exit 1; }
}
SM=$B/smoke_h200
prepare $SM --phase SMOKE --smoke-tag h200
if [ ! -f $SM/SMOKE_SUMMARY.json ]; then
  drive $SM || { say "smoke driver failed"; exit 1; }
  $PY smoke_summary_vt.py --campaign $SM/CAMPAIGN.json >> $LOG 2>&1
fi
grep -q '"status": "pass"' $SM/SMOKE_SUMMARY.json || { say "smoke failed"; exit 1; }
say "smoke passed on h200; waiting for the LR decision"
until [ -f $B/decision/LR_DECISION.json ] && grep -q '"complete": true' $B/decision/LR_DECISION.json; do sleep 60; done
say "LR decision present"
prepare $B/e1 --phase E1 --decision $B/decision/LR_DECISION.json
say "E1 started (h200)"
drive $B/e1 || { say "E1 driver failed"; exit 1; }
say "E1 complete"
