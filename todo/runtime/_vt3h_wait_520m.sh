#!/bin/bash
# Wait for the 300M VT3H stage (both sources) to report complete, then run 520M.
# Absolute paths throughout: the driver hands the campaign path to a worker whose cwd
# is the code directory, so a relative path does not resolve there.
# Refuses if either 300M driver reports failed, or if 300M is still incomplete when the
# wait runs out. The pilot gate is re-checked by run_vt3h_full.sh itself.
set -u
R=/home/wenbin/Muon_reasoning
PY=$R/venv/bin/python
A=$R/reports/RR_VT3H_20261203/main_300m_A/RUN_STATE_a100.json
M=$R/reports/RR_VT3H_20261203/main_300m_M/RUN_STATE_a100.json
LOG=$R/reports/RR_VT3H_20261203/_wait_520m.log
exec >>"$LOG" 2>&1
echo "=== armed $(date -u +%FT%TZ) ==="
state() { [ -f "$1" ] || { echo missing; return; }; $PY -I -c "import json,sys;print(json.load(open(sys.argv[1])).get('status','?'))" "$1"; }
for i in $(seq 1 2000); do
  a=$(state "$A"); m=$(state "$M")
  echo "$(date -u +%H:%M:%S) 300m A=$a M=$m"
  if [ "$a" = failed ] || [ "$m" = failed ]; then
    echo "REFUSING: a 300M driver failed; inspect before running 520m."; exit 1
  fi
  if [ "$a" = complete ] && [ "$m" = complete ]; then break; fi
  sleep 300
done
a=$(state "$A"); m=$(state "$M")
if [ "$a" != complete ] || [ "$m" != complete ]; then
  echo "REFUSING: 300M not complete after waiting (A=$a M=$m)."; exit 1
fi
echo "=== 300M complete; starting 520m $(date -u +%FT%TZ) ==="
bash $R/scripts/rr_vartrace_v3_harder_20261203/run_vt3h_full.sh --read mean --scales "520m"
echo "=== 520m run exited rc=$? $(date -u +%FT%TZ) ==="
