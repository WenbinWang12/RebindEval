#!/bin/bash
# Tranche A: the 48 coverage cells at 130M on worlds 3-5, OSU H100.
#
# These are MORE BLOCKS OF THE REGISTERED STUDY, not a new one. The study string and cell-id prefix
# are deliberately unchanged so the new cells land in the same analysis as worlds 0-2; the six-world
# reading is then produced by merge_vt3_campaigns.py, because vt3_analyze.py takes a single
# --campaign and would otherwise report a three-world result with no error at all.
#
# Three traps this script is shaped around, all of them previously hit:
#  1. gate_vt2.py finds the smoke by globbing <smoke-root>/smoke*/SMOKE_SUMMARY.json. A report
#     directory named anything else is invisible to it however well the smoke went.
#  2. World != rotation for w4 and w5 (w4 is rotation 0 seed 20261021, w5 is rotation 1 seed
#     20261021). The derived registrar reads both from each world's manifest, so a wrong schedule
#     is a loud KeyError rather than a quietly wrong block.
#  3. The two sources carry different learning rates at 130M (A: AdamW 1e-4 / Muon 1e-3;
#     M: AdamW 3e-5 / Muon 3e-4). They are read per source from DESIGN_VT3_4SCALE.json, never
#     copied from one to the other.
#
# GPU rule: H100 uses 0-3. (H200 would be 4-7.)
set -u

R=/research/nfs_liu_1736/wang.21020/Muon_reasoning
PY=/local/scratch/wang.21020/Muon_reasoning/venv/bin/python
D=$R/scripts/rr_vartrace_v3_coverage_20261026
BASE=$R/reports/RR_VT3W_130M_20261203
DATA=$R/data/rr_vartrace_v3_cov
DESIGN=$R/reports/RR_4SCALE_20261121/DESIGN_VT3_4SCALE.json
SRCMAN=$R/reports/RR_VARTRACE_V1_20261024/EXPECTED_SOURCES_130m.json
RUNS=$R/runs/rr_vt3w/130m
HC=h100
GPUS=0,1,2,3
WORLDS=3,4,5
SM=$BASE/smoke_h100

# run_vt2.py compares socket.gethostname() against the campaign's recorded hostname, and on this
# host that is the FQDN. Registering `hostname -s` gives a campaign that passes the gate and then
# dies in the driver with "wrong host for this host class". Ask Python for the same string the
# check will use, rather than guessing which of hostname / -s / -f matches.
HOSTNAME=$($PY -c 'import socket; print(socket.gethostname())')

cd "$R"
mkdir -p "$BASE" "$RUNS"

# ------------------------------------------------------------------ smoke
if [ ! -f "$SM/SMOKE_SUMMARY.json" ]; then
  echo "=== smoke $(date '+%F %T')"
  [ -f "$SM/EXECUTION_GATE.json" ] || $PY $D/gate_vt2.py --campaign "$SM/CAMPAIGN.json" --smoke-root "$BASE"
  $PY $D/run_vt2.py --campaign "$SM/CAMPAIGN.json" \
     --campaign-sha256 "$(sha256sum "$SM/CAMPAIGN.json" | cut -d' ' -f1)" --host-class "$HC" \
     > "$SM/driver_$HC.log" 2>&1
  $PY $D/smoke_summary_vt.py --campaign "$SM/CAMPAIGN.json"
fi
grep -q '"status": "pass"' "$SM/SMOKE_SUMMARY.json" || { echo "smoke failed -- nothing else runs" >&2; exit 1; }
echo "=== smoke passed"

# ------------------------------------------------------------------ the 48 main cells
for s in A M; do
  OUT=$BASE/main_130m_$s
  if [ ! -f "$OUT/CAMPAIGN.json" ]; then
    echo "=== registering source $s, worlds $WORLDS $(date '+%F %T')"
    $PY -I prepare_vt3w_campaign.py --task vt3 --size 130m --phase MAIN --worlds "$WORLDS" \
      --design "$DESIGN" --root "$R" --code-dir "$D" --data "$DATA" \
      --source-manifest "$SRCMAN" --report "$OUT" --run-root "$RUNS" \
      --host-class "$HC" --hostname "$HOSTNAME" --gpus "$GPUS" --python "$PY" \
      --microbatch 16 --sources "$s"
  fi
  [ -f "$OUT/EXECUTION_GATE.json" ] || $PY $D/gate_vt2.py --campaign "$OUT/CAMPAIGN.json" --smoke-root "$BASE"
  n=$(python3 -c "import json;print(len(json.load(open('$OUT/CAMPAIGN.json'))['cells']))")
  echo "=== source $s: driving $n cells $(date '+%F %T')"
  $PY $D/run_vt2.py --campaign "$OUT/CAMPAIGN.json" \
     --campaign-sha256 "$(sha256sum "$OUT/CAMPAIGN.json" | cut -d' ' -f1)" --host-class "$HC" \
     > "$OUT/driver_$HC.log" 2>&1
  echo "=== source $s: complete $(date '+%F %T')"
done

echo
echo "TRANCHE A DONE $(date '+%F %T')"
echo "For the SIX-world reading, merge with the worlds 0-2 campaign first -- pointing the analyzer"
echo "at this campaign alone reports a three-world result with no error:"
echo "  $PY -I merge_vt3_campaigns.py --out <view> <w0-2>/CAMPAIGN.json $BASE/main_130m_<s>/CAMPAIGN.json"
echo "  $PY $D/vt3_analyze.py --campaign <view>/CAMPAIGN.json --rescore <rescore>/vt_rescore.py --out <view>/RESULT"
