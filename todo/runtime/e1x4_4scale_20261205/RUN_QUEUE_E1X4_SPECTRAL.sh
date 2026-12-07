#!/bin/bash
# Serial queue for the spectral arms of the E1X4 4-scale extension (budget 4x) on one OSU host, one size:
# SMOKE -> smoke summary -> E1. Both campaigns are registered by prepare_e1x4_4scale_spectral.py from the
# iGSM spectral learning-rate decision of that size and gated by the stack's unmodified gate_e1x4_4scale.py.
# The gate is pointed at this size's e1x4_spectral folder, so the main campaign needs a passing smoke of the
# spectral optimizer on this host class; the adamw/muon smokes of the same trainer do not count for it.
#
# usage: RUN_QUEUE_E1X4_SPECTRAL.sh h200|h100 <size> <sha256 of the decision file>
# The decision file must already be at <report root>/<size>/e1x4_spectral/E4F_SPECTRAL_LR_DECISION.json.
# Derived from RUN_QUEUE_H200_V2.sh (run_one); the driver claims idle permitted cards only.
set -u
HOST=${1:?host class}; SIZE=${2:?size}; DSHA=${3:?decision sha256}
R=/research/nfs_liu_1736/wang.21020/Muon_reasoning
case $HOST in
  h200) PY=/local/scratch2/wang.21020/Muon_reasoning/venv/bin/python ;;
  h100) PY=/local/scratch/wang.21020/Muon_reasoning/venv/bin/python ;;
  *) echo "host class must be h200 or h100"; exit 2 ;;
esac
S=$R/scripts/rr_e1x4_4scale_20261205_e1x4
T=$R/scripts/rr_e1x4_4scale_20261207_spectral_tools
D=$R/data/rr_surface_v4_E1x4
CAMP=$R/reports/RR_E1X4_4SCALE_20261205
BASE=$CAMP/$SIZE/e1x4_spectral
DECISION=$BASE/E4F_SPECTRAL_LR_DECISION.json
PANEL=$R/data/rr_surface_v4_E1s_selection/probe_S.jsonl
SRC=$R/reports/RR_VARTRACE_V1_20261024/EXPECTED_SOURCES_$SIZE.json
LOG=$CAMP/queue_spectral_$HOST.log
NEED_GB=${NEED_GB:-150}
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
py() { "$PY" -I "$@"; }
digest() { py -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"; }

run_one() {  # run_one <SMOKE|E1>
  local phase=$1 tag rep rr sha rc st ss
  [ "$phase" = SMOKE ] && tag=smoke_$HOST || tag=main_$HOST
  rep=$BASE/$tag
  rr=$R/runs/rr_e1x4_4scale/${tag%_$HOST}_${SIZE}_e1x4_spectral
  mkdir -p "$rr"
  cd "$S" || return 1
  if [ ! -f "$rep/CAMPAIGN.json" ]; then
    py "$T/prepare_e1x4_4scale_spectral.py" --phase "$phase" --size "$SIZE" --stack "$S" --data-root "$D" \
       --source-manifest "$SRC" --panel "$PANEL" --decision "$DECISION" --report "$rep" --run-root "$rr" \
       --host "$HOST" >> "$LOG" 2>&1 || { say "prepare failed $phase $SIZE"; return 1; }
  fi
  py gate_e1x4_4scale.py --campaign "$rep/CAMPAIGN.json" --smoke-root "$BASE" \
     > "$rep/gate.out" 2>&1 || { say "gate failed $phase $SIZE: $(tail -1 "$rep/gate.out")"; return 1; }
  sha=$(digest "$rep/CAMPAIGN.json")
  say "launch $phase $SIZE spectral sha ${sha:0:16}"
  py run_e1.py --campaign "$rep/CAMPAIGN.json" --campaign-sha256 "$sha" --host-class "$HOST" \
     >> "$rep/driver.log" 2>&1
  rc=$?
  st=$(py -c 'import json,sys
try: print(json.load(open(sys.argv[1]))["status"])
except Exception: print("missing")' "$rep/RUN_STATE_$HOST.json")
  say "driver $phase $SIZE spectral rc=$rc status=$st"
  [ "$rc" -eq 0 ] && [ "$st" = complete ] || return 1
  if [ "$phase" = SMOKE ]; then
    py smoke_summary_e1.py --campaign "$rep/CAMPAIGN.json" >> "$LOG" 2>&1 || { say "smoke_summary failed $SIZE"; return 1; }
    ss=$(py -c 'import json,sys;print(json.load(open(sys.argv[1]))["status"])' "$rep/SMOKE_SUMMARY.json")
    say "smoke summary $SIZE spectral status=$ss"
    [ "$ss" = pass ] || return 1
  fi
  return 0
}

say "spectral queue ($HOST, $SIZE) started pid $$"
[ -f "$DECISION" ] || { say "STOP: no decision file at $DECISION"; exit 1; }
[ "$(digest "$DECISION")" = "$DSHA" ] || { say "STOP: decision file is not $DSHA"; exit 1; }
# one driver of ours at a time on this host, as in the queues this follows
while pgrep -u "$(id -un)" -f 'run_e1\.py --campaign' > /dev/null; do sleep 300; done
free=$(df -BG --output=avail "$R" | tail -1 | tr -dc 0-9)
[ "$free" -ge "$NEED_GB" ] || { say "STOP before $SIZE spectral: ${free}G free, ${NEED_GB}G wanted"; exit 1; }
run_one SMOKE || { say "STOP at SMOKE $SIZE spectral"; exit 1; }
run_one E1    || { say "STOP at E1 $SIZE spectral"; exit 1; }
say "spectral queue ($HOST, $SIZE) complete"
