#!/bin/bash
# E4F spectral arms, what follows the learning-rate grid (DESIGN_E4F.json, spectral_arms). 2026-11-22.
#   e4f_spectral_followup.sh <env file>
# The env file sets R, PY, HC, HN, NAME, GPUS, RUNS, T (template campaign) as for e4f_chain.sh, and TASK, SIZE, MB,
# and optionally REST_ENV (an env file for e4f_chain.sh with the "spectral" items of the other blocks on this host).
# Steps:
#   1. wait until the grid campaign <task>/<size>/spectral_lr/k0-o22 is complete (it is run by e4f_chain.sh);
#   2. apply the selection rule (e4f_select_spectral_lr.py). While a case has its best eligible point at an end of
#      the tested grid, register an extension campaign <task>/<size>/spectral_lr_x<r>/k0-o22 with the missing points
#      (prepare_e4f_campaign.py --stage spectral_lr --lrs ...), run it, select again; at most three rounds;
#   3. the decision file <task>/<size>/E4F_SPECTRAL_LR_DECISION.json is then final; write the marker
#      E4F_SPECTRAL_LR_DECISION.FINAL next to it (other hosts wait for it), and run e4f_chain.sh on REST_ENV.
# Extension campaigns run on this host class (block k0-o22 stays on one host class). Any failure stops the chain.
# prepare_e4f_campaign.py and e4f_chain.sh are used unchanged; registered CAMPAIGN.json files are never rewritten.
set -u
ENVF=${1:?env file}
. "$ENVF"
TOOLS=$R/scripts/rr_e4f_stage_tools_20261121
E=$R/reports/RR_E4F_20261121
V=$R/scripts/rr_e4f_${TASK}_20261121
base=$E/$TASK/$SIZE
grid=$base/spectral_lr/k0-o22
DEC=$base/E4F_SPECTRAL_LR_DECISION.json
LOG=$E/chain_${NAME}.log
log() { echo "$(date '+%F %T %Z') $*" >> "$LOG"; }
die() { log "CHAIN STOPPED: $*"; : > "$E/chain_${NAME}.FAILED"; exit 1; }
[ "$(hostname)" = "$HN" ] || { echo "wrong host: $(hostname) != $HN" >&2; exit 2; }
exec 9> "$E/chain_${NAME}.lock"
flock -n 9 || { echo "chain $NAME is already running" >&2; exit 3; }
rm -f "$E/chain_${NAME}.FAILED" "$E/chain_${NAME}.DONE"
log "chain start: name=$NAME host class=$HC pid=$$ task=$TASK size=$SIZE gpus=$GPUS (spectral learning-rate selection, then: ${REST_ENV:-nothing})"

complete() {   # $1 campaign dir: 0 if its RUN_STATE of this host class says complete
  "$PY" -I -c 'import json, sys
try:
    sys.exit(0 if json.load(open(sys.argv[1])).get("status") == "complete" else 1)
except (OSError, ValueError):
    sys.exit(1)' "$1/RUN_STATE_$HC.json"
}

prune_once() {   # delete checkpoint-*.pt of cells whose STATUS is complete; log each deletion (as in e4f_chain.sh)
  "$PY" -I - "$1" "$2" <<'PY'
import glob, json, os, sys, time
campaign = json.load(open(sys.argv[1]))
for cell in campaign["cells"]:
    status = os.path.join(campaign["report_root"], "workers", cell["id"], "STATUS.json")
    try:
        if json.load(open(status))["status"] != "complete":
            continue
    except (OSError, ValueError, KeyError):
        continue
    for path in sorted(glob.glob(os.path.join(cell["run_dir"], "checkpoint-*.pt"))):
        size = os.path.getsize(path)
        os.unlink(path)
        with open(sys.argv[2], "a") as f:
            f.write(json.dumps({"time": time.time(), "cell": cell["id"], "deleted": os.path.basename(path), "bytes": size,
                                "reason": "training checkpoint of a completed, fully scored cell"}) + "\n")
PY
}

waited=0
until complete "$grid"; do
  [ $waited = 0 ] && log "waiting for the grid campaign spectral_lr/k0-o22 to complete"; waited=1
  sleep 120
done
log "grid campaign complete"

camps=("$grid/CAMPAIGN.json")
r=0
while [ -f "$base/spectral_lr_x$((r + 1))/k0-o22/CAMPAIGN.json" ]; do   # extension rounds of an earlier start of this chain
  r=$((r + 1)); x=$base/spectral_lr_x$r/k0-o22
  complete "$x" || break
  camps+=("$x/CAMPAIGN.json")
done
[ ${#camps[@]} -eq $((r + 1)) ] || r=$((r - 1))
while :; do
  args=(); for c in "${camps[@]}"; do args+=(--campaign "$c"); done
  "$PY" -I "$TOOLS/e4f_select_spectral_lr.py" --task "$TASK" --code-dir "$V" "${args[@]}" --out "$DEC" --max-extensions 3 >> "$LOG" 2>&1 \
    || die "learning-rate selection failed"
  EXT=$("$PY" -I -c 'import json, sys
d = json.load(open(sys.argv[1]))
print(",".join("%s:%g" % (k, v) for k, v in sorted(d["extend"].items())))' "$DEC") || die "cannot read $DEC"
  [ -z "$EXT" ] && break
  r=$((r + 1))
  x=$base/spectral_lr_x$r/k0-o22
  c=$x/CAMPAIGN.json
  log "extension round $r: $EXT"
  if [ ! -f "$c" ]; then
    mkdir -p "$base/spectral_lr_x$r" "$RUNS/$TASK/$SIZE"
    "$PY" -I "$TOOLS/prepare_e4f_campaign.py" --design "$E/DESIGN_E4F.json" --task "$TASK" --size "$SIZE" --template "$T" \
        --code-dir "$V" --run-root "$RUNS/$TASK/$SIZE" --host-class "$HC" --hostname "$HN" --gpus "$GPUS" --python "$PY" \
        --microbatch "$MB" --stage spectral_lr --block 0:20261022 --report "$x" --lrs "$EXT" >> "$LOG" 2>&1 \
      || die "extension round $r: registration failed"
  fi
  sha=$(sha256sum "$c" | cut -c1-64)
  if ! { [ -f "$x/EXECUTION_GATE.json" ] && grep -q "\"campaign_sha256\": \"$sha\"" "$x/EXECUTION_GATE.json"; }; then
    (cd "$V" && "$PY" gate_vt.py --campaign "$c" --smoke-root "$base") >> "$LOG" 2>&1 || die "extension round $r: execution gate failed"
  fi
  if ! complete "$x"; then
    log "extension round $r: driver start (campaign sha256 $sha)"
    ( exec 9>&-; while :; do sleep 240; prune_once "$c" "$x/RETENTION.jsonl"; done ) &
    pruner=$!
    "$PY" "$V/run_e1.py" --campaign "$c" --campaign-sha256 "$sha" --host-class "$HC" >> "$x/driver_$HC.log" 2>&1 9>&-; rc=$?
    kill "$pruner" 2> /dev/null; wait "$pruner" 2> /dev/null
    [ $rc = 0 ] || die "extension round $r: driver exit code $rc"
    prune_once "$c" "$x/RETENTION.jsonl"
    log "extension round $r: complete"
  fi
  camps+=("$c")
done
log "selection final after $r extension round(s): $("$PY" -I -c 'import json, sys
d = json.load(open(sys.argv[1]))
print("; ".join("%s %s %s" % (k, v["status"], v["best_lr"]) for k, v in sorted(d["decision"].items())))' "$DEC")"
: > "$base/E4F_SPECTRAL_LR_DECISION.FINAL"
: > "$E/chain_${NAME}.DONE"
if [ -n "${REST_ENV:-}" ]; then
  exec 9>&-
  exec bash "$TOOLS/e4f_chain.sh" "$REST_ENV"
fi
