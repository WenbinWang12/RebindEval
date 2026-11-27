#!/bin/bash
# E4F (DESIGN_E4F.json): runs campaigns one after another on one host class.   e4f_chain.sh <env file>
# The env file sets R (project root), PY, HC, HN, NAME, GPUS, RUNS (run root base on this host), and ITEMS, a bash
# array of "task|size|stage|block|microbatch|template" (stage: components, spectral; block rotation:seed;
# template: the frozen main-experiment CAMPAIGN.json of that task and scale). Optional ARMS_<task>_<size> limits the
# component arms (igsm/130m: the twelve arms that do not exist yet).
# For each item: register the campaign if it does not exist (a campaign registered for another host class is left
# to that host), make sure a passing smoke of the E4F trainer exists for this task, scale and host class (run one if
# not), write the execution gate, run the frozen driver run_e1.py. The driver waits for idle GPUs by itself and
# never uses a GPU that holds another process. While a campaign runs, the three training checkpoints of every
# completed cell are deleted (the final-step weights are kept by e4f_keep_spectra.py before the evaluator deletes
# them). Any failure stops the chain. Registered CAMPAIGN.json files are never rewritten.
set -u
ENVF=${1:?env file}
. "$ENVF"
TOOLS=$R/scripts/rr_e4f_stage_tools_20261121
E=$R/reports/RR_E4F_20261121
LOG=$E/chain_${NAME}.log
mkdir -p "$E"
log() { echo "$(date '+%F %T %Z') $*" >> "$LOG"; }
die() { log "CHAIN STOPPED: $*"; : > "$E/chain_${NAME}.FAILED"; exit 1; }
[ "$(hostname)" = "$HN" ] || { echo "wrong host: $(hostname) != $HN" >&2; exit 2; }
exec 9> "$E/chain_${NAME}.lock"
flock -n 9 || { echo "chain $NAME is already running" >&2; exit 3; }
rm -f "$E/chain_${NAME}.FAILED" "$E/chain_${NAME}.DONE"
log "chain start: name=$NAME host class=$HC pid=$$ items=${#ITEMS[@]} gpus=$GPUS"

code_dir() { echo "$R/scripts/rr_e4f_$1_h100x_20261127"; }
gate_script() { if [ "$1" = vartrace ]; then echo gate_vt.py; else echo gate_scale.py; fi; }
smoke_script() { if [ "$1" = vartrace ]; then echo smoke_summary_vt.py; else echo smoke_summary_e1.py; fi; }

smoke_ok() {   # $1 smoke root, $2 trainer
  "$PY" -I - "$1" "$HC" "$2" <<'PY'
import glob, hashlib, json, sys
root, hc, trainer = sys.argv[1:4]
h = hashlib.sha256(open(trainer, "rb").read()).hexdigest()
for p in sorted(glob.glob(root + "/smoke*/SMOKE_SUMMARY.json")):
    s = json.load(open(p))
    if s.get("status") == "pass" and s.get("host_class") == hc and s.get("trainer_sha256") == h:
        sys.exit(0)
sys.exit(1)
PY
}

prune_once() {   # delete checkpoint-*.pt of cells whose STATUS is complete; log each deletion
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

run_driver() {   # $1 code dir, $2 campaign json, $3 driver log
  local sha
  sha=$(sha256sum "$2" | cut -c1-64)
  "$PY" "$1/run_e1.py" --campaign "$2" --campaign-sha256 "$sha" --host-class "$HC" >> "$3" 2>&1 9>&-
}

for item in "${ITEMS[@]}"; do
  IFS='|' read -r task size stage block mb template <<< "$item"
  V=$(code_dir "$task")
  rot=${block%%:*}; seed=${block##*:}
  bname=k${rot}-o$((seed % 100))
  base=$E/$task/$size
  report=$base/$stage/$bname
  runs=$RUNS/$task/$size
  c=$report/CAMPAIGN.json
  mkdir -p "$base/$stage" "$runs"
  armvar=ARMS_${task}_${size//./p}
  common=(--design "$E/DESIGN_E4F.json" --task "$task" --size "$size" --template "$template" --code-dir "$V"
          --run-root "$runs" --host-class "$HC" --hostname "$HN" --gpus "$GPUS" --python "$PY" --microbatch "$mb")
  if [ ! -e "$report" ]; then
    extra=()
    [ "$stage" = components ] && [ -n "${!armvar:-}" ] && extra=(--arms "${!armvar}")
    [ "$stage" = spectral ] && [ "$bname" != k0-o22 ] && extra=(--decision "$base/E4F_SPECTRAL_LR_DECISION.json")
    "$PY" -I "$TOOLS/prepare_e4f_campaign.py" "${common[@]}" --stage "$stage" --block "$block" --report "$report" "${extra[@]}" >> "$LOG" 2>&1 \
      || { [ -f "$c" ] || die "$task/$size/$stage/$bname: registration failed"; }
  fi
  [ -f "$c" ] || die "$task/$size/$stage/$bname: directory exists without CAMPAIGN.json"
  classes=$("$PY" -I -c 'import json,sys; print(" ".join(sorted(json.load(open(sys.argv[1]))["hosts"])))' "$c")
  if [ "$classes" != "$HC" ]; then log "$task/$size/$stage/$bname: registered for host class '$classes': left to that host"; continue; fi
  if [ -f "$report/RUN_STATE_$HC.json" ] && grep -q '"status": "complete"' "$report/RUN_STATE_$HC.json"; then
    log "$task/$size/$stage/$bname: already complete"; continue
  fi
  if ! smoke_ok "$base" "$V/train_surface.py"; then
    n=1; sdir=$base/smoke_$HC
    while [ -e "$sdir" ]; do n=$((n + 1)); sdir=$base/smoke_${HC}_r$n; [ $n -gt 5 ] && die "$task/$size: too many failed smokes"; done
    log "$task/$size: no passing smoke of the E4F trainer on $HC; registering $(basename "$sdir")"
    "$PY" -I "$TOOLS/prepare_e4f_campaign.py" "${common[@]}" --stage smoke --block 0:20261022 --report "$sdir" >> "$LOG" 2>&1 || die "$task/$size: smoke registration failed"
    (cd "$V" && "$PY" "$(gate_script "$task")" --campaign "$sdir/CAMPAIGN.json" --smoke-root "$base") >> "$LOG" 2>&1 || die "$task/$size: smoke gate failed"
    run_driver "$V" "$sdir/CAMPAIGN.json" "$sdir/driver_$HC.log" || die "$task/$size: smoke driver failed ($(basename "$sdir"))"
    (cd "$V" && "$PY" "$(smoke_script "$task")" --campaign "$sdir/CAMPAIGN.json") >> "$LOG" 2>&1 || die "$task/$size: smoke summary failed"
    prune_once "$sdir/CAMPAIGN.json" "$sdir/RETENTION.jsonl"
    smoke_ok "$base" "$V/train_surface.py" || die "$task/$size: smoke did not pass on $HC"
    log "$task/$size: smoke passed on $HC"
  fi
  sha=$(sha256sum "$c" | cut -c1-64)
  if ! { [ -f "$report/EXECUTION_GATE.json" ] && grep -q "\"campaign_sha256\": \"$sha\"" "$report/EXECUTION_GATE.json"; }; then
    (cd "$V" && "$PY" "$(gate_script "$task")" --campaign "$c" --smoke-root "$base") >> "$LOG" 2>&1 || die "$task/$size/$stage/$bname: execution gate failed"
  fi
  log "$task/$size/$stage/$bname: driver start (campaign sha256 $sha, microbatch $mb)"
  ( exec 9>&-; while :; do sleep 240; prune_once "$c" "$report/RETENTION.jsonl"; done ) &
  pruner=$!
  t0=$(date +%s)
  run_driver "$V" "$c" "$report/driver_$HC.log"; rc=$?
  kill "$pruner" 2> /dev/null; wait "$pruner" 2> /dev/null
  [ $rc = 0 ] || die "$task/$size/$stage/$bname: driver exit code $rc after $(( $(date +%s) - t0 ))s (see driver_$HC.log and workers/)"
  prune_once "$c" "$report/RETENTION.jsonl"
  log "$task/$size/$stage/$bname: complete in $(( $(date +%s) - t0 ))s"
done
log "chain finished: all items done or skipped"
: > "$E/chain_${NAME}.DONE"
