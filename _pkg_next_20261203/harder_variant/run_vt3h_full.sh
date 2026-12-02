#!/bin/bash
# Run the harder-variant full grid -- but only if the registered pilot gate opens.
#
# DESIGN_VT3H_20261203.json fixes the decision rule in advance: the full grid runs at
# --family-offset 16 only if the pilot's Rebind reading lands in 30-70%. This script enforces that
# in code rather than trusting whoever runs it to remember, because the whole value of the gate is
# that it was fixed before the numbers existed.
#
# It reads the pilot through pilot_calibrate.py, which reports exactly ONE blind reading (the mean
# over both optimizers, or AdamW alone) and has no code path that computes the Muon - AdamW gap. So
# this script cannot open its own gate on the effect the variant exists to measure.
#
# If the gate is shut, it prints the registered next setting and stops. Re-register before running
# anything at a different offset -- do not edit the offset here.
#
#   bash run_vt3h_full.sh [--read mean|adamw] [--scales "300m 520m 1.2b"]
set -euo pipefail

R=/home/wenbin/Muon_reasoning
PY=$R/venv/bin/python
D=$R/scripts/rr_vartrace_v3_harder_20261203
BASE=$R/reports/RR_VT3H_20261203
DATA=$R/data/rr_vartrace_v3_harder_d69
HC=a100
HN=alibaba-10
GPUS=4,5,6,7
READ=mean
SCALES="300m 520m 1.2b"

while [ $# -gt 0 ]; do
  case "$1" in
    --read)   READ=$2; shift 2;;
    --scales) SCALES=$2; shift 2;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done

cd "$D"

# ---------------------------------------------------------------------------- the gate
PILOTS=""
for s in A M; do
  [ -d "$BASE/pilot_main_$s" ] && PILOTS="$PILOTS $BASE/pilot_main_$s"
done
[ -n "$PILOTS" ] || { echo "no pilot campaign found under $BASE -- run run_vt3h_pilot.sh first" >&2; exit 1; }

echo "=== registered pilot gate, read '$READ' ==="
# shellcheck disable=SC2086
GATE_OUT=$($PY -I pilot_calibrate.py --read "$READ" $PILOTS)
echo "$GATE_OUT"

# Parse the machine-readable verdict, never the prose. The advice pilot_calibrate.py prints when the
# gate is shut necessarily contains the phrases "too easy" and "too hard" as guidance, so grepping
# its text misreports an unreadable pilot as one that came out above the band.
VERDICT=$(grep -E '^GATE: ' <<<"$GATE_OUT" | tail -1 | awk '{print $2}')
[ -n "$VERDICT" ] || { echo "pilot_calibrate.py printed no GATE: line -- refusing to guess" >&2; exit 4; }

if [ "$VERDICT" != accept ]; then
  echo
  echo "GATE SHUT (verdict: $VERDICT). The full grid is NOT run." >&2
  case "$VERDICT" in
    too_easy)   echo "Reading above the band. Registered next setting: --family-offset 32 (depth 10-13)." >&2;;
    too_hard)   echo "Reading below the band. Registered next setting: --family-offset 8 (depth 4-7)." >&2;;
    split)      echo "The two sources fall on opposite sides of the band. This is not a case the" >&2
                echo "registered rule covers, so it needs a decision and a re-registration, not a" >&2
                echo "script: pick one offset for BOTH sources and record why." >&2;;
    unreadable) echo "The pilot has no completed evaluations yet. Nothing was run; try again when" >&2
                echo "run_vt3h_pilot.sh has finished." >&2;;
    *)          echo "Unrecognised verdict. Nothing was run." >&2;;
  esac
  echo "Re-register the design before compiling data at a different offset." >&2
  exit 3
fi
echo
echo "GATE OPEN -- the pilot reading is inside the band. Running the full grid at offset 16."
echo

# ---------------------------------------------------------------------------- the grid
# Staged smallest first so it can be stopped early once the reading is clear.
for SIZE in $SCALES; do
  case "$SIZE" in
    300m) MB=16; SRCMAN=$R/reports/RR_VARTRACE_V1_20261024/EXPECTED_SOURCES_300m.json;;
    520m) MB=16; SRCMAN=$R/reports/RR_VARTRACE_V1_20261024/EXPECTED_SOURCES_520m.json;;
    1.2b) MB=16; SRCMAN=$R/reports/RR_GSMS_1P2B_A100_20261030/EXPECTED_SOURCES_1.2b.json;;
    *) echo "unknown scale $SIZE" >&2; exit 2;;
  esac
  RUNS=$R/runs/rr_vt3h/$SIZE

  # Each scale needs its own passing smoke on this host class. The report dir must be named
  # smoke* -- gate_vt2.py locates it by globbing <smoke-root>/smoke*/SMOKE_SUMMARY.json, and a
  # differently named directory is invisible to it however well the smoke went.
  SM=$BASE/smoke_${SIZE}_${HC}
  if [ "$SIZE" = 300m ]; then SM=$BASE/smoke_$HC; fi    # already passed for 300m
  if [ ! -f "$SM/SMOKE_SUMMARY.json" ]; then
    echo "--- $SIZE: smoke"
    mkdir -p "$RUNS"
    $PY -I prepare_vt3h_campaign.py --task vt3 --size "$SIZE" --phase SMOKE \
      --design "$BASE/DESIGN_VT3H_20261203.json" --root "$R" --code-dir "$D" --data "$DATA" \
      --source-manifest "$SRCMAN" --report "$SM" --run-root "$RUNS" \
      --host-class "$HC" --hostname "$HN" --gpus "$GPUS" --python "$PY" --microbatch "$MB" \
      --sources A --smoke-tag "${SIZE}_${HC}"
    $PY gate_vt2.py --campaign "$SM/CAMPAIGN.json" --smoke-root "$BASE"
    $PY run_vt2.py --campaign "$SM/CAMPAIGN.json" \
      --campaign-sha256 "$(sha256sum "$SM/CAMPAIGN.json" | cut -d' ' -f1)" --host-class "$HC" \
      > "$SM/driver_$HC.log" 2>&1
    $PY smoke_summary_vt.py --campaign "$SM/CAMPAIGN.json"
  fi
  grep -q '"status": "pass"' "$SM/SMOKE_SUMMARY.json" || { echo "$SIZE: smoke failed" >&2; exit 1; }
  echo "--- $SIZE: smoke passed"

  for s in A M; do
    OUT=$BASE/main_${SIZE}_$s
    if [ ! -f "$OUT/CAMPAIGN.json" ]; then
      $PY -I prepare_vt3h_campaign.py --task vt3 --size "$SIZE" --phase MAIN \
        --design "$BASE/DESIGN_VT3H_20261203.json" --root "$R" --code-dir "$D" --data "$DATA" \
        --source-manifest "$SRCMAN" --report "$OUT" --run-root "$RUNS" \
        --host-class "$HC" --hostname "$HN" --gpus "$GPUS" --python "$PY" --microbatch "$MB" \
        --sources "$s"
    fi
    [ -f "$OUT/EXECUTION_GATE.json" ] || \
      $PY gate_vt2.py --campaign "$OUT/CAMPAIGN.json" --smoke-root "$BASE"
    echo "--- $SIZE source $s: driving $(grep -c '"id"' "$OUT/CAMPAIGN.json" || true) registered entries"
    $PY run_vt2.py --campaign "$OUT/CAMPAIGN.json" \
      --campaign-sha256 "$(sha256sum "$OUT/CAMPAIGN.json" | cut -d' ' -f1)" --host-class "$HC" \
      > "$OUT/driver_$HC.log" 2>&1
    echo "--- $SIZE source $s: complete"
  done
done

echo
echo "FULL GRID DONE for: $SCALES"
echo "Read it with the UNMODIFIED analyzer, which carries the pre-registered EQUIV = 0.29."
echo "This grid runs the full budget and is read at the final step, so --step is not needed;"
echo "only a reading at an earlier step (Route A) uses vt3_analyze_at.py."
echo "  $PY $D/vt3_analyze.py --help"
