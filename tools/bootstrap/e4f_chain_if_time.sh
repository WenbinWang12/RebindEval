#!/bin/bash
# 2026-11-25. For a host with a fixed end time: starts e4f_chain.sh on an env file only if its (single) campaign is
# expected to finish in time.   e4f_chain_if_time.sh <marker of the previous chain> <report dir of the previous
# campaign> <env file> <deadline, epoch seconds>
# Waits for the marker. Expected duration = wall time of the previous campaign (RUN_STATE of this host class) x 1.10
# + 30 minutes. If now + expected > deadline, nothing is registered or started and the reason is logged.
set -u
MARK=${1:?}; PREV=${2:?}; ENVF=${3:?}; DEADLINE=${4:?}
. "$ENVF"
E=$R/reports/RR_E4F_20261121
LOG=$E/chain_${NAME}.log
echo "$(date '+%F %T %Z') waiting for $(basename "$MARK"); deadline $(date -d @"$DEADLINE" '+%F %T %Z') (pid $$)" >> "$LOG"
until [ -f "$MARK" ]; do
  [ "$(date +%s)" -ge "$DEADLINE" ] && { echo "$(date '+%F %T %Z') NOT STARTED: the deadline passed while waiting" >> "$LOG"; exit 0; }
  sleep 120
done
need=$("$PY" -I -c 'import json, sys
s = json.load(open(sys.argv[1]))
print(int((s["finished"] - s["started"]) * 1.10 + 1800))' "$PREV/RUN_STATE_$HC.json") || { echo "$(date '+%F %T %Z') NOT STARTED: cannot read the previous campaign duration" >> "$LOG"; exit 1; }
now=$(date +%s)
if [ $((now + need)) -gt "$DEADLINE" ]; then
  echo "$(date '+%F %T %Z') NOT STARTED: needs ${need}s, $((DEADLINE - now))s left before the deadline; nothing registered" >> "$LOG"
  : > "$E/chain_${NAME}.NOT_STARTED"
  exit 0
fi
echo "$(date '+%F %T %Z') time check passed: needs ${need}s, $((DEADLINE - now))s left" >> "$LOG"
exec bash "$R/scripts/rr_e4f_stage_tools_20261121/e4f_chain.sh" "$ENVF"
