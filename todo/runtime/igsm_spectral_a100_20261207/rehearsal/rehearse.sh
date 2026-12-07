#!/bin/bash
# Rehearsal of e4f_igsm_spectral_select_a100.sh without a GPU: the chain script and the selector are the real files;
# the registrar, gate, driver, panel S evaluator and e4f_chain.sh are stubs that write files of the real shapes in a
# scratch directory, and nvidia-smi is a stub that reports idle cards. The stub driver holds the per-card lock while
# a cell "runs", as worker_e1.py does, so the lane has to take its turn.
#   rehearse.sh <chain script> <selector> <real select_lr_scale.py> <python>
# Prints one line per check and a final count; exit code 0 only if every check passed.
set -u
CHAIN=$(readlink -f "${1:?chain script}"); SEL=$(readlink -f "${2:?selector}"); RULE=$(readlink -f "${3:?select_lr_scale.py}"); PY=${4:?python}
TOP=$(mktemp -d /tmp/igsm_sel_rehearsal.XXXXXX)
PASS=0; FAIL=0
ok() { if [ "$1" = 0 ]; then PASS=$((PASS + 1)); echo "ok    $2"; else FAIL=$((FAIL + 1)); echo "FAIL  $2"; fi; }

build() {   # $1 sandbox name: a fresh tree with the stubs; sets SCR
  SCR=$TOP/$1
  mkdir -p "$SCR"/{bin,tools,V,my,E,runs,locks}
  cp "$CHAIN" "$SCR/my/e4f_igsm_spectral_select_a100.sh"; cp "$SEL" "$SCR/my/e4f_select_spectral_lr.py"; cp "$RULE" "$SCR/V/select_lr_scale.py"
  echo '{"design": "stub"}' > "$SCR/E/DESIGN_E4F.json"
  printf '{"id": "s1"}\n{"id": "s2"}\n' > "$SCR/panel.jsonl"
  printf '#!/bin/bash\necho 0\n' > "$SCR/bin/nvidia-smi"; chmod +x "$SCR/bin/nvidia-smi"
  cat > "$SCR/V/landscape.py" <<'PY'
import math
def score(source, arm, lr):
    key = (source, arm)
    if key == ("A", "spectral_p05"):
        return 40.0 if lr > 5e-3 else 50 + 10 * math.log10(lr / 1e-4)      # best at 3e-3, an edge: one extension, then final
    if key == ("A", "spectral_p1"):
        return 55.0
    if key == ("M", "spectral_p05"):
        return {3e-5: 40.0, 1e-4: 70.0, 3e-4: 60.0, 1e-3: 30.0}[lr]          # interior best: final at once
    return {3e-6: 20.0, 1e-5: 80.0, 3e-5: 70.0, 1e-4: 60.0, 3e-4: 50.0, 1e-3: 40.0}[lr]   # two extensions, final 1e-5
def g1(source, arm, lr):
    return 80.0 if (source, arm) == ("A", "spectral_p1") else 95.0          # A/p1: no eligible point
PY
  cat > "$SCR/tools/prepare_e4f_campaign.py" <<'PY'
import argparse, hashlib, json, sys
from pathlib import Path
ap = argparse.ArgumentParser()
for name in ("design", "task", "size", "template", "code-dir", "run-root", "host-class", "hostname", "gpus", "python",
             "microbatch", "stage", "block", "report"):
    ap.add_argument("--" + name, required=True)
ap.add_argument("--lrs", default="")
a = ap.parse_args()
report = Path(a.report)
if report.exists():
    raise FileExistsError(report)
assert a.stage == "spectral_lr" and a.block == "0:20261022" and a.task == "igsm"
wanted = {}
if a.lrs:
    for item in a.lrs.split(","):
        case, lr = item.split(":")
        wanted.setdefault(case, []).append(float(lr))
else:
    for s, lrs in (("A", [1e-4, 3e-4, 1e-3, 3e-3]), ("M", [3e-5, 1e-4, 3e-4, 1e-3])):
        for arm in ("spectral_p05", "spectral_p1"):
            wanted[f"{s}/{arm}"] = lrs
cells = []
for case, lrs in sorted(wanted.items()):
    s, arm = case.split("/")
    for lr in lrs:
        cid = f"e4f-igsm-{a.size}-{s}-{arm}-lr{lr:g}-k0-o22"
        cells.append({"id": cid, "unit": f"{s}-{arm}-lr{lr:g}", "arm": arm, "source": s, "optimizer": "spectral",
                      "main_lr": lr, "steps": 682, "eval_steps": [682], "rotation": 0, "order_seed": 20261022,
                      "run_dir": str(Path(a.run_root) / cid)})
panel = Path(a.design).parent.parent / "panel.jsonl"
camp = {"size": a.size, "phase": "E4F", "report_root": str(report), "eval_root": str(report / "evaluations"),
        "run_root": a.run_root, "cells": cells,
        "hosts": {a.host_class: {"hostname": a.hostname, "gpus": [int(g) for g in a.gpus.split(",")]}},
        "selection_panel": {"path": str(panel), "sha256": hashlib.sha256(panel.read_bytes()).hexdigest()},
        "e4f": {"task": "igsm", "size": a.size, "stage": "spectral_lr", "block": "k0-o22"}}
report.mkdir(parents=True)
(report / "CAMPAIGN.json").write_text(json.dumps(camp, indent=2) + "\n")
print(json.dumps({"campaign": str(report / "CAMPAIGN.json"), "cells": len(cells)}))
PY
  cat > "$SCR/V/gate_scale.py" <<'PY'
import argparse, hashlib, json
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--campaign", type=Path, required=True); ap.add_argument("--smoke-root", required=True)
a = ap.parse_args()
(a.campaign.parent / "EXECUTION_GATE.json").write_text(json.dumps(
    {"status": "pass", "campaign_sha256": hashlib.sha256(a.campaign.read_bytes()).hexdigest()}, indent=2) + "\n")
print('{"status": "pass"}')
PY
  cat > "$SCR/V/run_e1.py" <<'PY'
"""Stub driver: one thread per card; a cell holds the card's lock while it runs, then the card is left free a moment."""
import argparse, fcntl, hashlib, json, os, sys, threading, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import landscape
ap = argparse.ArgumentParser()
ap.add_argument("--campaign", type=Path, required=True); ap.add_argument("--campaign-sha256", required=True); ap.add_argument("--host-class", required=True)
a = ap.parse_args()
assert hashlib.sha256(a.campaign.read_bytes()).hexdigest() == a.campaign_sha256
camp = json.loads(a.campaign.read_text())
report, locks, top = Path(camp["report_root"]), Path(os.environ["LOCKS"]), Path(os.environ["STUB_TOP"])
bad = os.environ.get("STUB_DRIVER_FAIL_CELL", "")
queue, guard, failed = list(camp["cells"]), threading.Lock(), []
def note(rec):
    with open(top / "intervals.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
def work(gpu):
    while True:
        with guard:
            if not queue or failed:
                return
            cell = queue.pop(0)
        while True:
            lock = open(locks / f"rr_surface_gpu{gpu}.lock", "a")
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                lock.close(); time.sleep(0.05)
        start = time.time()
        (report / "workers" / cell["id"]).mkdir(parents=True, exist_ok=True)
        run = Path(cell["run_dir"]); run.mkdir(parents=True, exist_ok=True)
        time.sleep(0.5)
        status = "failed" if cell["id"] == bad else "complete"
        if status == "complete":
            for name in ("checkpoint-0682.pt", "checkpoint-best.pt", "checkpoint-final.pt"):
                (run / name).write_bytes(b"x" * 1000)
            (run / "run_manifest.json").write_text(json.dumps({"status": "pass", "steps": 682}))
            out = Path(camp["eval_root"]) / cell["id"] / "step0682"; out.mkdir(parents=True, exist_ok=True)
            g = landscape.g1(cell["source"], cell["arm"], cell["main_lr"]) / 100
            (out / "G1_SUMMARY.json").write_text(json.dumps({"family": {"f1": {"official": g}, "f2": {"official": g}}}))
        else:
            failed.append(cell["id"])
        (report / "workers" / cell["id"] / "STATUS.json").write_text(json.dumps({"status": status, "cell": cell["id"]}, indent=2) + "\n")
        note({"kind": "worker", "gpu": gpu, "cell": cell["id"], "start": start, "end": time.time()})
        lock.close()
        time.sleep(0.4)          # the real driver looks again only every 30 s: the card is free for a moment
threads = [threading.Thread(target=work, args=(g,)) for g in camp["hosts"][a.host_class]["gpus"]]
[t.start() for t in threads]; [t.join() for t in threads]
(report / f"RUN_STATE_{a.host_class}.json").write_text(json.dumps({"status": "failed" if failed else "complete"}, indent=2) + "\n")
sys.exit(1 if failed else 0)
PY
  cat > "$SCR/V/eval_s_panel_opfix.py" <<'PY'
"""Stub of the panel S evaluator: same arguments, same output file, needs the final checkpoint as the real one does."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import landscape
ap = argparse.ArgumentParser()
ap.add_argument("--campaign", type=Path, required=True); ap.add_argument("--cell", required=True)
ap.add_argument("--panel", type=Path, required=True); ap.add_argument("--panel-sha256", required=True); ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
top = Path(os.environ["STUB_TOP"])
start = time.time()
out = a.out / a.cell
if (out / "COMPLETE.json").exists():
    sys.exit(0)
assert hashlib.sha256(a.panel.read_bytes()).hexdigest() == a.panel_sha256, "selection panel changed"
cell = next(c for c in json.loads(a.campaign.read_text())["cells"] if c["id"] == a.cell)
if not (Path(cell["run_dir"]) / "checkpoint-0682.pt").is_file():
    sys.exit("final checkpoint missing")
if os.environ.get("STUB_S_FAIL_CELL") == a.cell and not (top / "s_fail_disabled").exists():
    sys.exit(3)
time.sleep(0.6)
s = landscape.score(cell["source"], cell["arm"], cell["main_lr"])
out.mkdir(parents=True, exist_ok=True)
(out / "COMPLETE.json").write_text(json.dumps({"status": "pass", "cell": a.cell, "source": cell["source"], "main_lr": cell["main_lr"],
    "panel_sha256": a.panel_sha256, "select_namex": s + 1, "select_bothx": s - 1, "selection_score": s}, indent=2) + "\n")
with open(top / "intervals.jsonl", "a") as f:
    f.write(json.dumps({"kind": "S", "gpu": int(os.environ["CUDA_VISIBLE_DEVICES"]), "cell": a.cell, "start": start, "end": time.time()}) + "\n")
PY
  printf '#!/bin/bash\necho "rest chain called with $1" >> "%s/rest_called.txt"\n' "$SCR" > "$SCR/tools/e4f_chain.sh"
  cat > "$SCR/env.sh" <<EOF
R=$SCR/R
PY=$PY
HC=a100
HN=$(hostname)
NAME=rehearsal
GPUS=91,92
RUNS=$SCR/runs
T=$SCR/template.json
SIZE=520m
MB=8
SELECTOR_SHA256=$(sha256sum < "$SEL" | cut -c1-64)
REST_ENV=$SCR/rest.env
TOOLS=$SCR/tools
E=$SCR/E
V=$SCR/V
export LOCKS=$SCR/locks STUB_TOP=$SCR LANE_STAGGER=0.1 LANE_POLL=0.2 PRUNE_EVERY=3
EOF
}

chain() { ( PATH=$SCR/bin:$PATH timeout 180 bash "$SCR/my/e4f_igsm_spectral_select_a100.sh" "$SCR/env.sh" ); }

keeper() {   # stand-in for the keep daemon: holds the final-step weights of source-A cells only
  while [ ! -e "$SCR/keeper.stop" ]; do
    for st in "$SCR"/E/igsm/520m/*/k0-o22/workers/*-A-*/STATUS.json; do
      [ -f "$st" ] || continue
      grep -q '"status": "complete"' "$st" || continue
      d=$SCR/runs/igsm/520m/_export_keep/$(basename "$(dirname "$st")")
      [ -e "$d/weights-0682.pt" ] || { mkdir -p "$d"; : > "$d/weights-0682.pt"; }
    done
    sleep 0.1
  done
}

verify_done() {   # $1 label: the checks of a chain that ran to its end
  "$PY" -I - "$SCR" "$1" <<'PY'
import json, sys, glob, os
from pathlib import Path
scr, label = Path(sys.argv[1]), sys.argv[2]
base = scr / "E/igsm/520m"
res = []
def check(cond, text):
    res.append((bool(cond), text))
check((scr / "E/chain_rehearsal.DONE").exists() and not (scr / "E/chain_rehearsal.FAILED").exists(), "DONE marker, no FAILED marker")
rounds = sorted(p.name for p in base.glob("spectral_lr*"))
check(rounds == ["spectral_lr", "spectral_lr_x1", "spectral_lr_x2"], f"grid and exactly two extension campaigns ({rounds})")
def pts(name):
    c = json.loads((base / name / "k0-o22/CAMPAIGN.json").read_text())
    return sorted((x["source"] + "/" + x["arm"], x["main_lr"]) for x in c["cells"])
check(len(pts("spectral_lr")) == 16, "grid has 16 cells")
check(pts("spectral_lr_x1") == [("A/spectral_p05", 0.01), ("M/spectral_p1", 1e-05)], f"round 1 points {pts('spectral_lr_x1')}")
check(pts("spectral_lr_x2") == [("M/spectral_p1", 3e-06)], f"round 2 points {pts('spectral_lr_x2')}")
files = [base / f"E4F_SPECTRAL_LR_DECISION.round{r}.json" for r in range(3)]
check(all(f.exists() for f in files) and not (base / "E4F_SPECTRAL_LR_DECISION.round3.json").exists(), "one decision file per round, rounds 0 to 2")
final = base / "E4F_SPECTRAL_LR_DECISION.json"
check(final.exists() and final.read_bytes() == files[2].read_bytes(), "final decision is the last round, byte for byte")
check((base / "E4F_SPECTRAL_LR_DECISION.md").exists() and (base / "E4F_SPECTRAL_LR_DECISION.FINAL").exists(), "decision table and FINAL marker")
d = json.loads(final.read_text())
got = {k: (v["status"], v["best_lr"]) for k, v in d["decision"].items()}
want = {"A/spectral_p05": ("final", 0.003), "A/spectral_p1": ("unresolved_no_eligible_point", None),
        "M/spectral_p05": ("final", 0.0001), "M/spectral_p1": ("final", 1e-05)}
check(got == want, f"decision {got}")
check(d["complete"] is True and d["unresolved"] == ["A/spectral_p1"] and d["extension_rounds_used"] == 2 and d["size"] == "520m" and d["task"] == "igsm",
      "decision: complete, one unresolved case, two rounds, igsm 520m")
check([c["campaign"] for c in d["campaigns"]] == [f"520m/{n}/k0-o22/CAMPAIGN.json" for n in ("spectral_lr", "spectral_lr_x1", "spectral_lr_x2")],
      "decision names the three campaigns in order")
cells = []
for name in ("spectral_lr", "spectral_lr_x1", "spectral_lr_x2"):
    c = json.loads((base / name / "k0-o22/CAMPAIGN.json").read_text())
    cells += [(base / name / "k0-o22", x) for x in c["cells"]]
check(len(cells) == 19 and all((rep / "S" / x["id"] / "COMPLETE.json").exists() for rep, x in cells), "all 19 cells have a panel S result")
left = {x["id"]: sorted(os.path.basename(p) for p in glob.glob(x["run_dir"] + "/checkpoint-*.pt")) for _, x in cells}
check(all("checkpoint-0682.pt" not in v for v in left.values()), "no final checkpoint left once S is scored")
a_cells = [k for k in left if "-A-" in k]; m_cells = [k for k in left if "-M-" in k]
check(all(left[k] == [] for k in a_cells), "held cells (source A): every checkpoint deleted")
check(all(left[k] == ["checkpoint-best.pt", "checkpoint-final.pt"] for k in m_cells), "cells not held (source M): best and final kept for the spectra")
ret = []
for name in ("spectral_lr", "spectral_lr_x1", "spectral_lr_x2"):
    p = base / name / "k0-o22/RETENTION.jsonl"
    ret += [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
check(len(ret) == 3 * len(a_cells) + len(m_cells) and all(r["bytes"] == 1000 and r["reason"] for r in ret), f"retention log: {len(ret)} deletions, each with size and reason")
iv = [json.loads(l) for l in (scr / "intervals.jsonl").read_text().splitlines()]
clash = 0
for i, x in enumerate(iv):
    for y in iv[i + 1:]:
        if x["gpu"] == y["gpu"] and "S" in (x["kind"], y["kind"]) and x["start"] < y["end"] and y["start"] < x["end"]:
            clash += 1
n_s = sum(1 for x in iv if x["kind"] == "S")
check(clash == 0 and n_s == 19 and {x["gpu"] for x in iv} <= {91, 92}, f"{n_s} S evaluations on the permitted cards, never while a cell or another evaluation held the card")
check(not list(base.glob("*/k0-o22/S/.claims/*")) and not list(base.glob("*/k0-o22/S/.driver_running")) and not list(base.glob("*/k0-o22/S/FAILED")), "no claim, driver flag or failure note left")
check((scr / "rest_called.txt").read_text().strip() == f"rest chain called with {scr}/rest.env", "the rest chain was started with REST_ENV")
log = (scr / "E/chain_rehearsal.log").read_text()
check("selection final after 2 extension round(s)" in log and "CHAIN STOPPED" not in log.split("chain start")[-1], "log: selection final after 2 rounds")
for okay, text in res:
    print(("ok    " if okay else "FAIL  ") + f"[{label}] {text}")
(scr / "verify_count.txt").write_text(f"{sum(1 for okay, _ in res if okay)} {sum(1 for okay, _ in res if not okay)}\n")
PY
  local good bad
  if read -r good bad < "$SCR/verify_count.txt"; then PASS=$((PASS + good)); FAIL=$((FAIL + bad)); rm "$SCR/verify_count.txt"
  else FAIL=$((FAIL + 1)); echo "FAIL  [$1] the checker did not finish"; fi
}

# ---- 1. the whole chain: grid, two extension rounds, final decision, rest chain; keep daemon holds source-A cells
build happy
keeper & KP=$!
chain; rc=$?
: > "$SCR/keeper.stop"; wait $KP
ok $rc "[happy] chain exit code 0"
verify_done happy

# ---- 2. a panel S evaluation fails: no further evaluation, cells finish, final checkpoints kept, chain stops
build sfail
BADS=e4f-igsm-520m-A-spectral_p05-lr0.001-k0-o22
( export STUB_S_FAIL_CELL=$BADS; chain ); rc=$?
g=$SCR/E/igsm/520m/spectral_lr/k0-o22
[ $rc = 1 ]; ok $? "[sfail] chain exit code 1"
[ -f "$SCR/E/chain_rehearsal.FAILED" ] && [ ! -f "$SCR/E/chain_rehearsal.DONE" ]; ok $? "[sfail] FAILED marker, no DONE marker"
[ -f "$g/S/FAILED" ] && grep -q "$BADS" "$g/S/FAILED"; ok $? "[sfail] S/FAILED names the cell"
grep -q '"status": "complete"' "$g/RUN_STATE_a100.json"; ok $? "[sfail] the driver ran to its end"
[ ! -e "$SCR/E/igsm/520m/E4F_SPECTRAL_LR_DECISION.round0.json" ] && [ ! -d "$SCR/E/igsm/520m/spectral_lr_x1" ]; ok $? "[sfail] no selection, no extension campaign"
scored=$(ls "$g"/S/*/COMPLETE.json 2> /dev/null | wc -l)
[ "$scored" -lt 16 ]; ok $? "[sfail] evaluations stopped after the failure ($scored of 16 scored)"
miss=0; for c in $("$PY" -I -c 'import json,sys; print(" ".join(c["id"] for c in json.load(open(sys.argv[1]))["cells"]))' "$g/CAMPAIGN.json"); do
  if [ -f "$g/S/$c/COMPLETE.json" ]; then [ ! -e "$SCR/runs/igsm/520m/$c/checkpoint-0682.pt" ] || miss=$((miss + 1))
  else [ -f "$SCR/runs/igsm/520m/$c/checkpoint-0682.pt" ] || miss=$((miss + 1)); fi; done
ok $miss "[sfail] final checkpoint kept for every unscored cell, deleted for every scored one"
[ -z "$(ls -A "$g/S/.claims")" ] && [ ! -e "$g/S/.driver_running" ]; ok $? "[sfail] no claim or driver flag left"

# ---- 3. after review (failure note removed, cause gone) the same chain is started again and finishes
rm "$g/S/FAILED"; : > "$SCR/s_fail_disabled"
keeper & KP=$!
chain; rc=$?
: > "$SCR/keeper.stop"; wait $KP
ok $rc "[resume] chain exit code 0 on the second start"
[ "$(grep -c 'driver start' "$SCR/E/chain_rehearsal.log")" = 3 ]; ok $? "[resume] the grid driver was not started a second time (3 driver starts in all: grid, round 1, round 2)"
verify_done resume

# ---- 4. a cell fails in training: the driver exits non-zero, the lane does not hang, the chain stops
build dfail
( export STUB_DRIVER_FAIL_CELL=e4f-igsm-520m-M-spectral_p05-lr0.0003-k0-o22; chain ); rc=$?
[ $rc = 1 ]; ok $? "[dfail] chain exit code 1 (and it returned: the lane did not wait for cells that never complete)"
grep -q 'CHAIN STOPPED: spectral_lr: driver exit code 1' "$SCR/E/chain_rehearsal.log"; ok $? "[dfail] log names the driver failure"
[ ! -e "$SCR/E/igsm/520m/E4F_SPECTRAL_LR_DECISION.round0.json" ]; ok $? "[dfail] no selection"

# ---- 5. a second instance is refused while the first holds the chain lock
build twice
( flock -n 9 && sleep 3 ) 9> "$SCR/E/chain_rehearsal.lock" &
sleep 0.5; chain 2> /dev/null; rc=$?; wait
[ $rc = 3 ] && [ ! -d "$SCR/E/igsm" ]; ok $? "[twice] second instance exits 3 and registers nothing"

# ---- 6. a selector that is not the registered file stops the chain before anything is registered
build selsha
sed -i 's/^SELECTOR_SHA256=.*/SELECTOR_SHA256=0000/' "$SCR/env.sh"
chain; rc=$?
[ $rc = 1 ] && [ ! -d "$SCR/E/igsm" ] && grep -q 'selector is not the registered file' "$SCR/E/chain_rehearsal.log"; ok $? "[selsha] wrong selector: exit 1, nothing registered"

# ---- 7. a wrong host name is refused
build host
sed -i 's/^HN=.*/HN=some-other-host/' "$SCR/env.sh"
chain 2> /dev/null; rc=$?
[ $rc = 2 ] && [ ! -d "$SCR/E/igsm" ]; ok $? "[host] wrong host: exit 2, nothing registered"

echo "checks passed: $PASS   failed: $FAIL   (scratch: $TOP)"
[ "$FAIL" = 0 ] && rm -rf "$TOP"
[ "$FAIL" = 0 ]
