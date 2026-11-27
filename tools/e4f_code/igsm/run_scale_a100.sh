#!/bin/bash
# RR-surface-v5 scale study on the new server's 8 A100s (user, 2026-10-28: every idle card may be used).
# Derived from run_scale_a800.sh. Usage: run_scale_a100.sh <size> <microbatch>
# 1) smoke (4 steps, both optimizers) and gate; 2) LR grid (8 units x 2 optimizers, rotation k0, seed 22) with the
# final step scored by the worker and panel S scored by lanes on any idle GPU; 3) decision (+ one extension round if a
# best point sits at a grid end); 4) E1 blocks at the selected LRs; 5) curve lanes score the remaining weight steps of
# every selected-LR run. Every stage is idempotent and fails closed.
R=/home/wenbin/Muon_reasoning
SIZE=${1:-1.2b}
MB=${2:-8}
TAG=v5${SIZE/./p}
V=$R/scripts/rr_surface_v5_scale_20261024
B=$R/reports/RR_SURFACE_V5_SCALE_20261024/$SIZE
RUNS=$R/runs/rr_surface_v5_scale/$SIZE
DATA=$R/data/rr_surface_v4_E1s
PANEL=$R/data/rr_surface_v4_E1s_selection/probe_S.jsonl
SRC=$R/reports/RR_SURFACE_V5_SCALE_20261024/EXPECTED_SOURCES_${SIZE}.json
PY=/home/wenbin/Muon_reasoning/venv/bin/python
LOG=$B/LAUNCH.log
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export WANDB_MODE=offline HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p $B $RUNS
cd $V
say() { echo "$(date '+%F %T') $*" >> $LOG; }
drive() {   # campaign dir
  local C=$1/CAMPAIGN.json H
  H=$(sha256sum $C | cut -d" " -f1)
  $PY run_e1.py --campaign $C --campaign-sha256 $H --host-class a100 > $1/driver.log 2>&1
}
prepare() {  # report dir, extra args
  local D=$1; shift
  [ -f $D/CAMPAIGN.json ] || $PY prepare_scale_campaign.py --size $SIZE --host a100 --microbatch $MB --data-root $DATA --panel $PANEL \
      --source-manifest $SRC --report $D --run-root $RUNS "$@" >> $LOG 2>&1 || { say "prepare failed: $D"; exit 1; }
  $PY gate_scale.py --campaign $D/CAMPAIGN.json --smoke-root $B >> $LOG 2>&1 || { say "gate failed: $D"; exit 1; }
}
free_gpu() {   # print one idle A800 not locked by our jobs, else nothing
  for g in 0 1 2 3 4 5 6 7; do
    [ "$(nvidia-smi --id=$g --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1024 ] || continue
    flock -n /tmp/rr_surface_gpu$g.lock true && { echo $g; return; }
  done
}
s_lane() {   # score panel S for every finished cell of the given campaigns, on idle GPUs, until all are done
  local PSHA; PSHA=$(sha256sum $PANEL | cut -d" " -f1)
  mkdir -p $B/S/.claims
  while true; do
    local todo=0
    for C in "$@"; do
      for cell in $($PY -c "import json;print(' '.join(c['id'] for c in json.load(open('$C/CAMPAIGN.json'))['cells']))"); do
        [ -f $B/S/$cell/COMPLETE.json ] && continue
        todo=1
        st=$C/workers/$cell/STATUS.json
        grep -q '"status": "complete"' $st 2>/dev/null || continue
        mkdir $B/S/.claims/$cell 2>/dev/null || continue
        g=$(free_gpu)
        if [ -z "$g" ]; then rmdir $B/S/.claims/$cell; continue; fi
        ( CUDA_VISIBLE_DEVICES=$g flock -n /tmp/rr_surface_gpu$g.lock $PY -I eval_s_panel_opfix.py --campaign $C/CAMPAIGN.json \
            --cell $cell --panel $PANEL --panel-sha256 $PSHA --out $B/S >> $B/S/lane_$g.log 2>&1 \
            || { say "panel S failed $cell gpu$g"; rmdir $B/S/.claims/$cell; } ) &
        sleep 60
      done
    done
    [ $todo = 0 ] && break
    sleep 60
  done
  wait
}
# 1) smoke
SM=$B/smoke_a100
prepare $SM --phase SMOKE --smoke-tag a100
if [ ! -f $SM/SMOKE_SUMMARY.json ]; then
  drive $SM || { say "smoke driver failed"; exit 1; }
  $PY smoke_summary_e1.py --campaign $SM/CAMPAIGN.json >> $LOG 2>&1
fi
grep -q '"status": "pass"' $SM/SMOKE_SUMMARY.json || { say "smoke failed"; exit 1; }
say "smoke passed"
# 2) LR grid
LR=$B/lr
prepare $LR --phase LR
say "LR grid driver started"
drive $LR &
DRV=$!
sleep 120
s_lane $LR
wait $DRV || { say "LR driver failed"; exit 1; }
CAMPS="--campaign $LR/CAMPAIGN.json"
$PY -I select_lr_scale.py $CAMPS --s-root $B/S --out $B/decision >> $LOG 2>&1
# 3) one extension round per flagged case (half a decade beyond the best end)
EXT=$($PY -c "import json; d=json.load(open('$B/decision/LR_DECISION.json'))['decision']; print(','.join('%s:%g' % (k, v['extend_lr']) for k, v in sorted(d.items()) if v['extend']))")
if [ -n "$EXT" ]; then
  say "LR extension: $EXT"
  prepare $B/lr_ext --phase LR --extend "$EXT"
  drive $B/lr_ext &
  DRV=$!
  sleep 120
  s_lane $B/lr_ext
  wait $DRV || { say "LR extension driver failed"; exit 1; }
  CAMPS="$CAMPS --campaign $B/lr_ext/CAMPAIGN.json"
  $PY -I select_lr_scale.py $CAMPS --s-root $B/S --out $B/decision >> $LOG 2>&1
fi
grep -q '"complete": true' $B/decision/LR_DECISION.json || { say "LR decision incomplete (see decision/LR_DECISION.md)"; exit 1; }
say "LR decision final"
# 4) E1 blocks at the selected LRs
prepare $B/e1 --phase E1 --decision $B/decision/LR_DECISION.json
say "E1 driver started"
drive $B/e1 || { say "E1 driver failed"; exit 1; }
say "E1 training and final-step scoring complete"
# 5) learning curves: the remaining weight steps of every selected-LR run (LR-phase best points and all E1 cells)
REST=20,30,45,70,100,150,220,320,460
mkdir -p $B/curves/.claims
JOBS=$($PY -c "
import json
d = json.load(open('$B/decision/LR_DECISION.json'))['decision']
best = {v['best_cell'] for v in d.values()}
out = []
for c in ['$LR', '$B/lr_ext', '$B/e1']:
    try:
        camp = json.load(open(c + '/CAMPAIGN.json'))
    except FileNotFoundError:
        continue
    out += [c + '/CAMPAIGN.json:' + x['id'] for x in camp['cells'] if camp['phase'] == 'E1' or x['id'] in best]
print(' '.join(out))")
for job in $JOBS; do
  C=${job%%:*}; cell=${job##*:}
  mkdir $B/curves/.claims/$cell 2>/dev/null || continue
  until g=$(free_gpu); [ -n "$g" ]; do sleep 60; done
  ( CUDA_VISIBLE_DEVICES=$g flock -n /tmp/rr_surface_gpu$g.lock $PY -I surface_eval_scale_opfix.py --campaign $C --cell $cell \
      --delete-weights --steps $REST >> $B/curves/lane_$g.log 2>&1 || { say "curve scoring failed $cell gpu$g"; rmdir $B/curves/.claims/$cell; } ) &
  sleep 90
done
wait
say "curves complete"
