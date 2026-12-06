#!/bin/bash
# Serial queue for the role-wise iGSM arm at the larger scales on one OSU host (written 2026-12-05).
#
#   bash RUN_ROLEWISE_QUEUE_V2.sh h200 "300m"
#   bash RUN_ROLEWISE_QUEUE_V2.sh h100 "520m 1.2b"
#
# V2 (2026-12-06): RUN_ROLEWISE_QUEUE.sh with one change, the role-wise smoke check it runs. The first check
# asked a smoke for all twenty role-wise units, and a smoke scores 8 rows per probe, so it failed on smokes
# that had passed. This queue runs rolewise_smoke_check_v2.py, which lives beside it and outside the
# registered stack. AMENDMENT_ROLEWISE_SMOKE_CHECK_V2_20261206.md is the record of the change.
#
# It first waits for this host's E1X4 queue to end, so that one driver at a time asks for this host's
# cards. Then, per size: SMOKE -> smoke summary -> role-wise smoke check -> prune the smoke's checkpoints
# -> main campaign with the checkpoint pruner beside it. It stops at the first failure.
# AMENDMENT_ROLEWISE_4SCALE_20261205.md is the record.
set -u
HOST=${1:?host class: h100 or h200}
SIZES=${2:?sizes, e.g. "520m 1.2b"}
R=/research/nfs_liu_1736/wang.21020/Muon_reasoning
case $HOST in
  h200) PY=/local/scratch2/wang.21020/Muon_reasoning/venv/bin/python; E1X4Q=RUN_QUEUE_H200_V2.sh ;;
  h100) PY=/local/scratch/wang.21020/Muon_reasoning/venv/bin/python;  E1X4Q=RUN_QUEUE_H100.sh ;;
  *) echo "bad host class $HOST"; exit 2 ;;
esac
S=$R/scripts/rr_rolewise_4scale_20261205
QD=$R/scripts/rr_rolewise_4scale_20261205_queue   # this script and the version-2 smoke check
CAMP=$R/reports/RR_ROLEWISE_4SCALE_20261205
LOG=$CAMP/queue_$HOST.log
PRUNE_EVERY=300   # seconds between checkpoint-pruning passes
mkdir -p "$CAMP"
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
py() { "$PY" -I "$@"; }
status_of() { py -c 'import json,sys
try: print(json.load(open(sys.argv[1]))["status"])
except Exception: print("missing")' "$1"; }

run_one() {  # run_one <size> <SMOKE|E1>
  local size=$1 phase=$2 tag rep rr sha rc st src drv
  src=$R/reports/RR_VARTRACE_V1_20261024/EXPECTED_SOURCES_$size.json
  [ "$phase" = SMOKE ] && tag=smoke_$HOST || tag=main_$HOST
  rep=$CAMP/$size/$tag
  rr=$R/runs/rr_rolewise_4scale/${tag}_${size}
  mkdir -p "$(dirname "$rep")" "$rr"
  cd "$S" || return 1
  # a restarted queue does not repeat a smoke that already passed (its summary and check are never rewritten)
  if [ "$phase" = SMOKE ] && [ "$(status_of "$rep/SMOKE_SUMMARY.json")" = pass ] \
     && [ "$(status_of "$rep/ROLEWISE_SMOKE_CHECK.json")" = pass ]; then
    say "smoke $size already passed; not repeated"; return 0
  fi
  if [ ! -f "$rep/CAMPAIGN.json" ]; then
    py prepare_rolewise_4scale.py --phase "$phase" --size "$size" --source-manifest "$src" \
       --report "$rep" --run-root "$rr" --host "$HOST" >> "$LOG" 2>&1 \
       || { say "prepare failed $phase $size"; return 1; }
  fi
  if [ ! -f "$rep/EXECUTION_GATE.json" ]; then
    py gate_rolewise_4scale.py --campaign "$rep/CAMPAIGN.json" --smoke-root "$CAMP/$size" \
       > "$rep/gate.out" 2>&1 || { say "gate failed $phase $size: $(tail -1 "$rep/gate.out")"; return 1; }
  fi
  sha=$(py -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$rep/CAMPAIGN.json")
  say "launch $phase $size sha ${sha:0:16}"
  py run_e1.py --campaign "$rep/CAMPAIGN.json" --campaign-sha256 "$sha" --host-class "$HOST" \
     >> "$rep/driver.log" 2>&1 &
  drv=$!
  if [ "$phase" = E1 ]; then
    # prunes beside the driver and makes one more pass after the driver is gone; a pruner failure is not fatal
    py prune_complete_cells.py --campaign "$rep/CAMPAIGN.json" --watch "$PRUNE_EVERY" --until-pid "$drv" \
       >> "$rep/prune.log" 2>&1 || say "pruner ended with an error at $size (see prune.log); the driver is unaffected"
  fi
  wait "$drv"
  rc=$?
  st=$(status_of "$rep/RUN_STATE_$HOST.json")
  say "driver $phase $size rc=$rc status=$st"
  if [ "$phase" = E1 ]; then
    say "pruned $(ls "$rep"/workers/*/CHECKPOINTS_PRUNED.json 2>/dev/null | wc -l) of 16 cells at $size"
  fi
  [ "$rc" -eq 0 ] && [ "$st" = complete ] || return 1
  if [ "$phase" = SMOKE ]; then
    py smoke_summary_e1.py --campaign "$rep/CAMPAIGN.json" >> "$LOG" 2>&1 \
       || { say "smoke_summary failed $size"; return 1; }
    st=$(status_of "$rep/SMOKE_SUMMARY.json"); say "smoke summary $size status=$st"
    [ "$st" = pass ] || return 1
    py "$QD/rolewise_smoke_check_v2.py" --campaign "$rep/CAMPAIGN.json" >> "$LOG" 2>&1
    st=$(status_of "$rep/ROLEWISE_SMOKE_CHECK.json"); say "role-wise smoke check $size status=$st"
    [ "$st" = pass ] || return 1
    py prune_complete_cells.py --campaign "$rep/CAMPAIGN.json" --smoke >> "$rep/prune.log" 2>&1 \
       || say "smoke checkpoints not pruned at $size (not fatal)"
  fi
  return 0
}

say "role-wise queue V2 $HOST ($SIZES) started pid $$; waiting for $E1X4Q to end"
while pgrep -u "$(id -un)" -f "$E1X4Q" > /dev/null; do sleep 300; done   # by script name, however it was launched
say "$E1X4Q is no longer running; its last log line: $(tail -1 "$R/reports/RR_E1X4_4SCALE_20261205/$( [ "$HOST" = h100 ] && echo queue_h100.log || echo queue.log )" | cut -c1-160)"

# Free space the volume must have before a size starts (GB): four cells in flight plus the driver's own 60 GiB
# floor. In flight a cell holds its ten per-step weight files and one checkpoint: about 18 GB at 300M, 30 GB at
# 520M, 72 GB at 1.2B. The volume is shared, so a size that does not fit stops the queue instead of filling it.
# Added 2026-12-06, when the volume had 609 GB free against the 850 GB the amendment was written with.
need_gb() { case $1 in 300m) echo 150 ;; 520m) echo 200 ;; 1.2b) echo 350 ;; *) echo 350 ;; esac; }
free_gb() { df -BG --output=avail "$R" | tail -1 | tr -dc 0-9; }

for size in $SIZES; do
  free=$(free_gb); need=$(need_gb "$size")
  if [ -z "$free" ] || [ "$free" -lt "$need" ]; then
    say "STOP before $size: ${free:-unknown} GB free on the volume, $need GB required"; exit 1
  fi
  say "space check $size: $free GB free, $need GB required"
  run_one "$size" SMOKE || { say "STOP at SMOKE $size"; exit 1; }
  run_one "$size" E1    || { say "STOP at E1 $size"; exit 1; }
  say "done $size"
done
say "role-wise queue $HOST complete"
