#!/bin/bash
# Wait for the 520M VT3H stage (both sources) to report complete, then run 1.2B.
# Armed only after run_vt3h_full.sh --scales "520m" has itself passed the pilot gate and
# the 520M smoke; this launcher re-runs the same script, which re-checks the gate anyway.
# Refuses if either 520M driver reports failed, or if 520M is still incomplete when the
# wait runs out.
set -u
R=/home/wenbin/Muon_reasoning
PY=$R/venv/bin/python
A=$R/reports/RR_VT3H_20261203/main_520m_A/RUN_STATE_a100.json
M=$R/reports/RR_VT3H_20261203/main_520m_M/RUN_STATE_a100.json
LOG=$R/reports/RR_VT3H_20261203/_wait_1p2b.log
exec >>"$LOG" 2>&1
echo "=== armed $(date -u +%FT%TZ) ==="
state() { [ -f "$1" ] || { echo missing; return; }; $PY -I -c "import json,sys;print(json.load(open(sys.argv[1])).get('status','?'))" "$1"; }
for i in $(seq 1 2000); do
  a=$(state "$A"); m=$(state "$M")
  echo "$(date -u +%H:%M:%S) 520m A=$a M=$m"
  if [ "$a" = failed ] || [ "$m" = failed ]; then
    echo "REFUSING: a 520M driver failed; inspect before running 1.2B."; exit 1
  fi
  if [ "$a" = complete ] && [ "$m" = complete ]; then break; fi
  sleep 300
done
a=$(state "$A"); m=$(state "$M")
if [ "$a" != complete ] || [ "$m" != complete ]; then
  echo "REFUSING: 520M not complete after waiting (A=$a M=$m)."; exit 1
fi
echo "=== 520M complete; starting 1.2B $(date -u +%FT%TZ) ==="
bash $R/scripts/rr_vartrace_v3_harder_20261203/run_vt3h_full.sh --read mean --scales "1.2b"
echo "=== 1.2B run exited rc=$? $(date -u +%FT%TZ) ==="
