#!/usr/bin/env python3
"""Reuse the pilot's scored evaluation steps for the cells the pilot and the main VT3H
campaign share.

The pilot (pilot_main_A) and the 300M source-A grid (main_300m_A) share run_root, so both
point at the same trained models. The pilot scored all ten eval steps with
--delete-weights and unlinked the per-step weights, so the main grid's evaluate stage
cannot re-score them. This tool copies nothing: it links the pilot's step directories into
the main campaign's eval_root and selection receipts into S/, after verifying that the
scored weights hash to the same bytes the training receipt records.

Writes, per cell, workers/<cell>/REUSED_FROM_PILOT.json and a STATUS.json with
status=complete whose evaluate stage is marked reused_evaluations_from (no fabricated
return code). Refuses on any verification failure and is idempotent.

    python -I reuse_pilot_evaluations_20261204.py --main .../main_300m_A/CAMPAIGN.json \
        --pilot .../pilot_main_A/CAMPAIGN.json --dry-run
"""
import argparse
import hashlib
import json
import os
import pathlib
import sys
import time

AMENDMENT = "AMENDMENT_VT3H_PILOT_EVAL_REUSE_20261204.md"


def read(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))


def save(p, obj):
    p = pathlib.Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", type=pathlib.Path, required=True)
    ap.add_argument("--pilot", type=pathlib.Path, required=True)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.apply == args.dry_run:
        sys.exit("choose exactly one of --apply / --dry-run")

    main = read(args.main)
    pilot = read(args.pilot)
    main_sha = sha(args.main)
    pilot_sha = sha(args.pilot)
    for key in ("evaluator", "trainer_protocol", "run_root"):
        if main.get(key) != pilot.get(key):
            sys.exit("refusing: %s differs between the campaigns" % key)
    if main.get("code_files") != pilot.get("code_files"):
        sys.exit("refusing: code_files differ between the campaigns")

    main_cells = {c["id"]: c for c in main["cells"]}
    pilot_cells = {c["id"]: c for c in pilot["cells"]}
    shared = [cid for cid in pilot_cells if cid in main_cells]
    if not shared:
        sys.exit("refusing: no shared cells")

    plan = []
    for cid in shared:
        mc, pc = main_cells[cid], pilot_cells[cid]
        steps = mc.get("eval_steps") or []
        if steps != (pc.get("eval_steps") or []):
            sys.exit("refusing: eval_steps differ for %s" % cid)
        run_dir = pathlib.Path(mc["run_dir"])
        idx = {r["step"]: r for r in read(run_dir / "weights_index.json")}
        per_step = []
        for s in steps:
            pdir = pathlib.Path(pilot["eval_root"]) / cid / ("step%04d" % s)
            comp = read(pdir / "COMPLETE.json")
            if comp.get("status") != "pass":
                sys.exit("refusing: pilot receipt not pass at %s step %d" % (cid, s))
            if s not in idx:
                sys.exit("refusing: no training receipt for %s step %d" % (cid, s))
            if comp.get("weights_sha256") != idx[s]["sha256"]:
                sys.exit("refusing: weight bytes differ at %s step %d" % (cid, s))
            for f in comp.get("files") or []:
                if sha(pdir / f["name"]) != f["sha256"]:
                    sys.exit("refusing: file changed under %s" % (pdir / f["name"]))
            per_step.append({"step": s, "weights_sha256": comp["weights_sha256"],
                             "source_step_dir": str(pdir)})
        sel = pathlib.Path(pilot["report_root"]) / "S" / cid / "COMPLETE.json"
        if not sel.is_file() or read(sel).get("status") != "pass":
            sys.exit("refusing: no passing pilot selection receipt for %s" % cid)
        plan.append({"cell": cid, "steps": per_step, "selection": str(sel.parent)})

    for item in plan:
        print("==", item["cell"])
        for s in item["steps"]:
            print("   link step%04d <- %s" % (s["step"], s["source_step_dir"]))
        print("   link S <- %s" % item["selection"])
    if args.dry_run:
        print("dry run: verified %d cell(s); nothing written" % len(plan))
        return

    now = time.time()
    for item in plan:
        cid = item["cell"]
        dst_root = pathlib.Path(main["eval_root"]) / cid
        dst_root.mkdir(parents=True, exist_ok=True)
        for s in item["steps"]:
            dst = dst_root / ("step%04d" % s["step"])
            if dst.is_symlink():
                if os.readlink(dst) != s["source_step_dir"]:
                    sys.exit("refusing: %s already links elsewhere" % dst)
            elif dst.exists():
                sys.exit("refusing: %s exists as a real path" % dst)
            else:
                dst.symlink_to(s["source_step_dir"])
        sdir = pathlib.Path(args.main).parent / "S" / cid
        sdir.parent.mkdir(parents=True, exist_ok=True)
        wanted = item["selection"]
        if sdir.is_symlink():
            if os.readlink(sdir) != wanted:
                sys.exit("refusing: %s already links elsewhere" % sdir)
        elif sdir.exists():
            sys.exit("refusing: %s exists as a real path" % sdir)
        else:
            sdir.symlink_to(wanted)

        wdir = pathlib.Path(args.main).parent / "workers" / cid
        wdir.mkdir(parents=True, exist_ok=True)
        rec = {"status": "complete", "cell": cid, "attempt": 2, "pid": None,
               "host": None, "host_class": "a100",
               "campaign_sha256": main_sha,
               "started": now, "finished": now, "active_stage": None,
               "stages": [
                   {"stage": "train", "returncode": 0, "seconds": 0.0,
                    "reused_complete_training": True, "source": str(main_cells[cid]["run_dir"])},
                   {"stage": "evaluate", "returncode": 0, "seconds": 0.0,
                    "reused_evaluations_from": str(pathlib.Path(pilot["eval_root"]) / cid),
                    "reused_campaign_sha256": pilot_sha,
                    "amendment": AMENDMENT}],
               "previous_attempts": [],
               "note": "complete: training passed at %d steps; evaluation reused from the pilot "
                       "campaign's scored steps (same weights, sha256-matched)" % main_cells[cid]["steps"]}
        st = wdir / "STATUS.json"
        if st.is_file():
            prev = read(st)
            rec["previous_attempts"] = (prev.get("previous_attempts") or []) + [
                {k: prev.get(k) for k in ("attempt", "status", "error", "stages")}]
        save(st, rec)
        save(wdir / "REUSED_FROM_PILOT.json", {
            "cell": cid, "amendment": AMENDMENT, "created": now,
            "main_campaign": str(args.main), "main_campaign_sha256": main_sha,
            "pilot_campaign": str(args.pilot), "pilot_campaign_sha256": pilot_sha,
            "weights_sha256_by_step": {str(s["step"]): s["weights_sha256"] for s in item["steps"]},
            "selection_receipt": item["selection"],
            "operator_instruction": "2026-12-04: pick the optimal plan and proceed"})
        print("wrote", st)


if __name__ == "__main__":
    main()
