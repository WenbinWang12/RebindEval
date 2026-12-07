#!/bin/bash
# E4F, iGSM spectral arms on the A100 (DESIGN_E4F.json, spectral_arms): the learning-rate grid on block k0-o22 with
# panel S scored, the selection, its extension rounds, the final decision; then e4f_chain.sh on REST_ENV. 2026-12-07.
#   e4f_igsm_spectral_select_a100.sh <env file>
# The env file sets R, PY, HC, HN, NAME, GPUS, RUNS, T (template campaign) as for e4f_chain.sh, and SIZE, MB,
# SELECTOR_SHA256, and optionally REST_ENV (an env file for e4f_chain.sh with the "spectral" items of this scale).
#
# Derived from two scripts of this host: e4f_spectral_followup.sh (selection loop, extension rounds, markers) and
# run_scale_a100.sh (s_lane: panel S scored for each finished cell on an idle card). What differs from
# e4f_spectral_followup.sh, and why:
#   * the task is iGSM: gate_scale.py, and the derived selector e4f_select_spectral_lr.py that sits next to this
#     script (--task igsm; the frozen tool of this host accepts vartrace only). Its sha256 must be SELECTOR_SHA256.
#   * this script also registers and runs the grid itself instead of waiting for e4f_chain.sh to run it. e4f_chain.sh
#     deletes a cell's training checkpoints within four minutes of its completion, and eval_s_panel_opfix.py scores
#     the final checkpoint, so a grid run by e4f_chain.sh cannot be selected on (the 300M grid of 2026-12-01).
#   * panel S: eval_s_panel_opfix.py of the E4F iGSM code directory, unmodified, writes <campaign>/S/<cell>/ for
#     every completed cell, on a permitted card that is idle, holding the per-card lock all our jobs use.
#   * retention: of a completed cell, checkpoint-<final step>.pt is deleted once its S result exists; the other
#     checkpoint files once the keep daemon holds the cell's final-step weights (or has finished with the cell).
#     Each deletion is logged in <campaign>/RETENTION.jsonl, as e4f_chain.sh does.
#   * each selection round is written to E4F_SPECTRAL_LR_DECISION.round<r>.json and never overwritten; the last one
#     is copied to E4F_SPECTRAL_LR_DECISION.json, the name prepare_e4f_campaign.py --decision is given.
# prepare_e4f_campaign.py, the gate, the driver, the worker, the trainer, the evaluators and e4f_chain.sh are used
# unchanged; registered CAMPAIGN.json files are never rewritten. Any failure stops the chain; a failed panel S
# evaluation stops further S evaluations, lets the running cells finish, keeps their final checkpoints, and is
# never retried automatically.
set -u
ENVF=${1:?env file}
. "$ENVF"
TASK=igsm
TOOLS=${TOOLS:-$R/scripts/rr_e4f_stage_tools_20261121}
MY=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SELECTOR=${SELECTOR:-$MY/e4f_select_spectral_lr.py}
E=${E:-$R/reports/RR_E4F_20261121}
V=${V:-$R/scripts/rr_e4f_${TASK}_20261121}
base=$E/$TASK/$SIZE
DEC=$base/E4F_SPECTRAL_LR_DECISION.json
LOG=$E/chain_${NAME}.log
LOCKS=${LOCKS:-/tmp}
log() { echo "$(date '+%F %T %Z') $*" >> "$LOG"; }
die() { log "CHAIN STOPPED: $*"; : > "$E/chain_${NAME}.FAILED"; exit 1; }

complete() {   # $1 campaign dir: 0 if its RUN_STATE of this host class says complete
  "$PY" -I -c 'import json, sys
try:
    sys.exit(0 if json.load(open(sys.argv[1])).get("status") == "complete" else 1)
except (OSError, ValueError):
    sys.exit(1)' "$1/RUN_STATE_$HC.json"
}

cell_ids() { "$PY" -I -c 'import json, sys; print(" ".join(c["id"] for c in json.load(open(sys.argv[1]))["cells"]))' "$1"; }

prune_scored() {   # $1 CAMPAIGN.json, $2 retention log: delete what a completed cell no longer needs; log each deletion
  "$PY" -I - "$1" "$2" <<'PY'
import glob, json, os, sys, time
campaign = json.load(open(sys.argv[1]))
report = campaign["report_root"]
for cell in campaign["cells"]:
    try:
        if json.load(open(os.path.join(report, "workers", cell["id"], "STATUS.json")))["status"] != "complete":
            continue
    except (OSError, ValueError, KeyError):
        continue
    scored = os.path.isfile(os.path.join(report, "S", cell["id"], "COMPLETE.json"))
    keep = os.path.join(campaign["run_root"], "_export_keep", cell["id"])
    held = any(os.path.exists(os.path.join(keep, n))
               for n in ("weights-%04d.pt" % cell["steps"], "checkpoint-final.pt", "DONE"))
    final = "checkpoint-%04d.pt" % cell["steps"]
    for path in sorted(glob.glob(os.path.join(cell["run_dir"], "checkpoint-*.pt"))):
        name = os.path.basename(path)
        if name == final:
            if not scored:
                continue            # eval_s_panel_opfix.py reads this file
            reason = "final training checkpoint of a completed cell whose panel S result exists"
        else:
            if not held:
                continue            # the keep daemon falls back on checkpoint-final.pt for the update spectra
            reason = "training checkpoint of a completed, fully scored cell; final-step weights held for the spectra"
        size = os.path.getsize(path)
        os.unlink(path)
        with open(sys.argv[2], "a") as f:
            f.write(json.dumps({"time": time.time(), "cell": cell["id"], "deleted": name, "bytes": size,
                                "reason": reason}) + "\n")
PY
}

free_gpu() {   # print one permitted card that is idle and not locked by our jobs, else nothing
  local g
  for g in ${GPUS//,/ }; do
    [ "$(nvidia-smi --id="$g" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1024 ] || continue
    flock -n "$LOCKS/rr_surface_gpu$g.lock" true && { echo "$g"; return; }
  done
}

s_lane() {   # $1 campaign dir: score panel S for every completed cell; returns when nothing more can be scored
  local C=$1 cp=$1/CAMPAIGN.json cells cell g todo ready n=0
  mkdir -p "$C/S/.claims"
  cells=$(cell_ids "$cp")
  while :; do
    todo=0; ready=0; n=$((n + 1))
    for cell in $cells; do
      [ -f "$C/S/$cell/COMPLETE.json" ] && continue
      todo=1
      grep -q '"status": "complete"' "$C/workers/$cell/STATUS.json" 2> /dev/null || continue
      ready=1
      [ -f "$C/S/FAILED" ] && continue                      # a failed evaluation stops further ones
      mkdir "$C/S/.claims/$cell" 2> /dev/null || continue   # an evaluation of this cell is running
      g=$(free_gpu)
      if [ -z "$g" ]; then rmdir "$C/S/.claims/$cell"; continue; fi
      (
        exec 9>&-
        cd "$V" || exit 1
        CUDA_VISIBLE_DEVICES=$g flock -n -E 75 "$LOCKS/rr_surface_gpu$g.lock" "$PY" -I "$V/eval_s_panel_opfix.py" \
            --campaign "$cp" --cell "$cell" --panel "$PANEL" --panel-sha256 "$PSHA" --out "$C/S" \
            >> "$C/S/lane_gpu$g.log" 2>&1
        rc=$?
        if [ $rc = 0 ] && [ -f "$C/S/$cell/COMPLETE.json" ]; then
          log "panel S scored: $cell (gpu $g)"
        elif [ $rc = 75 ]; then
          :                                                  # the card was taken first; tried again later
        else
          log "panel S FAILED: $cell (gpu $g, exit code $rc; see $(basename "$C")/S/lane_gpu$g.log)"
          echo "$(date '+%F %T %Z') $cell gpu $g exit code $rc" >> "$C/S/FAILED"
        fi
        rmdir "$C/S/.claims/$cell"
      ) &
      sleep "${LANE_STAGGER:-20}"   # let the job allocate before the next idle-card probe
    done
    [ $((n % ${PRUNE_EVERY:-12})) = 0 ] && prune_scored "$cp" "$C/RETENTION.jsonl"   # about every two minutes
    [ $todo = 0 ] && break
    if [ ! -e "$C/S/.driver_running" ]; then
      [ $ready = 0 ] && break                                # the driver is gone and no completed cell is unscored
      [ -f "$C/S/FAILED" ] && [ -z "$(ls -A "$C/S/.claims")" ] && break
    fi
    sleep "${LANE_POLL:-10}"
  done
  wait
  prune_scored "$cp" "$C/RETENTION.jsonl"
}

run_campaign() {   # $1 report dir, then extra registrar arguments: register if new, gate, run the driver with S lanes
  local x=$1; shift
  local c=$x/CAMPAIGN.json sha rc lane classes missing
  if [ ! -f "$c" ]; then
    [ -e "$x" ] && die "$x exists without CAMPAIGN.json"
    mkdir -p "$(dirname "$x")" "$RUNS/$TASK/$SIZE"
    "$PY" -I "$TOOLS/prepare_e4f_campaign.py" --design "$E/DESIGN_E4F.json" --task "$TASK" --size "$SIZE" --template "$T" \
        --code-dir "$V" --run-root "$RUNS/$TASK/$SIZE" --host-class "$HC" --hostname "$HN" --gpus "$GPUS" --python "$PY" \
        --microbatch "$MB" --stage spectral_lr --block 0:20261022 --report "$x" "$@" >> "$LOG" 2>&1 \
      || die "registration failed: $x"
  fi
  classes=$("$PY" -I -c 'import json,sys; print(" ".join(sorted(json.load(open(sys.argv[1]))["hosts"])))' "$c")
  [ "$classes" = "$HC" ] || die "$x is registered for host class '$classes'"
  PANEL=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["selection_panel"]["path"])' "$c") || die "no selection panel in $c"
  PSHA=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["selection_panel"]["sha256"])' "$c") || die "no selection panel in $c"
  sha=$(sha256sum "$c" | cut -c1-64)
  if ! { [ -f "$x/EXECUTION_GATE.json" ] && grep -q "\"campaign_sha256\": \"$sha\"" "$x/EXECUTION_GATE.json"; }; then
    (cd "$V" && "$PY" gate_scale.py --campaign "$c" --smoke-root "$base") >> "$LOG" 2>&1 || die "execution gate failed: $x"
  fi
  mkdir -p "$x/S/.claims"
  rmdir "$x/S/.claims"/* 2> /dev/null     # claims of an earlier start of this chain (the chain lock makes us the only one)
  if ! complete "$x"; then
    log "$(basename "$(dirname "$x")"): driver start (campaign sha256 $sha, microbatch $MB)"
    : > "$x/S/.driver_running"
    ( exec 9>&-; s_lane "$x" ) &
    lane=$!
    t0=$(date +%s)
    "$PY" "$V/run_e1.py" --campaign "$c" --campaign-sha256 "$sha" --host-class "$HC" >> "$x/driver_$HC.log" 2>&1 9>&-; rc=$?
    rm -f "$x/S/.driver_running"
    wait "$lane"
    [ $rc = 0 ] || die "$(basename "$(dirname "$x")"): driver exit code $rc after $(( $(date +%s) - t0 ))s (see driver_$HC.log and workers/)"
    log "$(basename "$(dirname "$x")"): training and scoring complete in $(( $(date +%s) - t0 ))s"
  fi
  s_lane "$x"        # whatever is still unscored (cards are free now); nothing to do if the lane above finished
  [ -f "$x/S/FAILED" ] && die "panel S failed for a cell of $x (see S/FAILED); final checkpoints of unscored cells are kept"
  missing=$(for cell in $(cell_ids "$c"); do [ -f "$x/S/$cell/COMPLETE.json" ] || echo "$cell"; done)
  [ -z "$missing" ] || die "cells without a panel S result in $x: $missing"
  log "$(basename "$(dirname "$x")"): panel S complete for all cells"
}

[ "${E4F_IGSM_SOURCE_ONLY:-0}" = 1 ] && return 0     # rehearsal: the functions above are called by a test harness

[ "$(hostname)" = "$HN" ] || { echo "wrong host: $(hostname) != $HN" >&2; exit 2; }
exec 9> "$E/chain_${NAME}.lock"
flock -n 9 || { echo "chain $NAME is already running" >&2; exit 3; }
rm -f "$E/chain_${NAME}.FAILED" "$E/chain_${NAME}.DONE"
log "chain start: name=$NAME host class=$HC pid=$$ task=$TASK size=$SIZE gpus=$GPUS (grid with panel S, selection, then: ${REST_ENV:-nothing})"
[ "$(sha256sum < "$SELECTOR" | cut -c1-64)" = "$SELECTOR_SHA256" ] || die "selector is not the registered file ($SELECTOR_SHA256)"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

camps=()
r=0
x=$base/spectral_lr/k0-o22
run_campaign "$x"
camps+=("$x/CAMPAIGN.json")
while :; do
  args=(); for c in "${camps[@]}"; do args+=(--campaign "$c"); done
  out=$base/E4F_SPECTRAL_LR_DECISION.round$r.json
  if [ ! -f "$out" ]; then
    "$PY" -I "$SELECTOR" --task "$TASK" --code-dir "$V" "${args[@]}" --out "$out" --max-extensions 3 >> "$LOG" 2>&1 \
      || die "learning-rate selection failed (round $r)"
  fi
  EXT=$("$PY" -I -c 'import json, sys
d = json.load(open(sys.argv[1]))
assert d["extension_rounds_used"] == int(sys.argv[2]) and d["task"] == "igsm" and d["size"] == sys.argv[3]
print(",".join("%s:%g" % (k, v) for k, v in sorted(d["extend"].items())))' "$out" "$r" "$SIZE") || die "cannot read $out"
  [ -z "$EXT" ] && break
  r=$((r + 1))
  [ $r -le 3 ] || die "more than three extension rounds asked for"
  log "extension round $r: $EXT"
  x=$base/spectral_lr_x$r/k0-o22
  run_campaign "$x" --lrs "$EXT"
  camps+=("$x/CAMPAIGN.json")
done
if [ -f "$DEC" ]; then
  cmp -s "$out" "$DEC" || die "an existing $(basename "$DEC") differs from round $r; it is kept, inspect"
else
  cp "$out" "$DEC" && cp "${out%.json}.md" "${DEC%.json}.md" || die "cannot write $DEC"
fi
log "selection final after $r extension round(s): $("$PY" -I -c 'import json, sys
d = json.load(open(sys.argv[1]))
print("; ".join("%s %s %s" % (k, v["status"], v["best_lr"]) for k, v in sorted(d["decision"].items())))' "$DEC")"
: > "$base/E4F_SPECTRAL_LR_DECISION.FINAL"
: > "$E/chain_${NAME}.DONE"
if [ -n "${REST_ENV:-}" ]; then
  exec 9>&-
  exec bash "$TOOLS/e4f_chain.sh" "$REST_ENV"
fi
