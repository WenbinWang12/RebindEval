"""Register the role-wise iGSM 130M campaign (and its per-host smoke), without touching the frozen code.

The compiled data has the shape the frozen E1s runtime already reads: a train.jsonl, schedules of
682 steps of 64, and probe panels named M, G1 and G2 -- the two role-wise G2 panels ride inside
probe_G2.jsonl as separate `probe_unit`s, which is how E1s already carries its several report maps.
The one thing it cannot reuse is the contract's protocol string: `surface_contract.py` binds
"RR-surface-v4-E1" to the audited SC training rows, and the role-wise rows are compiled afresh, so
calling them E1 data would be false. The campaign therefore runs against a runtime derived from
scripts/rr_surface_v4_e1s_20261021 with that one constant changed -- the same kind of derivation by
which e1s itself came from e1 -- recorded in scripts/rr_rolewise_20261202/RUNTIME_PROVENANCE.json.
run_e1.py, worker_e1.py and surface_eval_e1.py are byte-identical; no evaluator is modified and
every check the contract performs still runs.

Blocks, per DESIGN_ROLEWISE_4SCALE.json at 130M: rotations k0 and k2 crossed with the three order
seeds, so six blocks; sources A and M; both optimizers; 24 cells. Learning rates are the iGSM
one-pass rates of this scale and source, taken from the design and NOT re-selected.

A campaign file is never rewritten once registered. This refuses to overwrite one.

Usage:
  python rolewise_prepare_campaign.py --phase SMOKE --host-class h100 --out <dir>
  python rolewise_prepare_campaign.py --phase E1 --out <dir>
  python rolewise_prepare_campaign.py --gate <campaign dir> --host-classes h100,h200
"""
import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("/research/nfs_liu_1736/wang.21020/Muon_reasoning")
CODE = ROOT / "scripts/rr_rolewise_20261202"
DATA = ROOT / "data/rr_rolewise_v1"
SCHEMA = "rr-surface-v4-e1-campaign"

ROTATIONS = (0, 2)
SEEDS = (20261021, 20261022, 20261023)
EVAL_STEPS = [20, 30, 45, 70, 100, 150, 220, 320, 460, 682]
# the iGSM one-pass learning rates of 130M, from the design; not re-selected
LRS = {"A": {"adamw": 1e-4, "muon": 1e-3}, "M": {"adamw": 3e-5, "muon": 3e-4}}
AUX_LR = 3e-5
SOURCE_PATH = {"A": ROOT / "models/adamw_130m_4", "M": ROOT / "models/muon_130m_4"}

HOSTS = {
    "h200": {"hostname": "ece-drf95318s.coeit.osu.edu", "gpus": [4, 5, 6, 7], "microbatch": 64,
             "min_free_to_claim": 1,
             "python": "/local/scratch2/wang.21020/Muon_reasoning/venv/bin/python"},
    "h100": {"hostname": "ece-cnc197130s.coeit.osu.edu", "gpus": [0, 1, 2, 3], "microbatch": 32,
             "min_free_to_claim": 2,
             "python": "/local/scratch/wang.21020/Muon_reasoning/venv/bin/python"},
}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def build(phase, out, host_class=None):
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "pass":
        raise ValueError("the compiled data did not pass its own audit")

    blocks = [(r, s) for r in ROTATIONS for s in SEEDS]
    sources = ["A", "M"]
    steps = 682
    evals = list(EVAL_STEPS)
    if phase == "SMOKE":
        # The frozen trainer permits a smoke horizon of 1, 2 or 4 steps only
        # (train_surface.py: "E1 scope permits the full registered horizon or separately
        # labeled smoke1/2/4 only"), so a smoke is four steps with one evaluation.
        blocks, sources, steps, evals = blocks[:1], ["A"], 4, [4]

    units, cells = [], []
    for source in sources:
        for rot, seed in blocks:
            unit_id = "%s-k%d-o%d" % (source, rot, seed % 100)
            pair = []
            for opt in ("adamw", "muon"):
                cid = "rolewise-130m-%s-%s-k%d-o%d" % (source, opt, rot, seed % 100)
                if phase == "SMOKE":
                    cid += "-smoke"
                sched = "schedules/schedule_k%d_s%d.jsonl" % (rot, seed)
                cells.append({
                    "id": cid, "unit": unit_id, "source": source,
                    "source_path": str(SOURCE_PATH[source]),
                    "optimizer": opt, "main_lr": LRS[source][opt], "aux_lr": AUX_LR,
                    "rotation": rot, "order_seed": seed,
                    "schedule": sched, "schedule_sha256": sha(DATA / sched),
                    "steps": steps, "schedule_total_steps": 682, "eval_steps": evals,
                    "run_dir": str(ROOT / "runs/rr_rolewise_v1" / cid),
                })
                pair.append(cid)
            units.append({"id": unit_id, "cells": pair, "launch_order": len(units)})

    probes = {}
    for name in ("M", "G1", "G2"):
        item = manifest["files"]["probe_%s" % name]
        probes[name] = {"path": str(DATA / item["path"]), "sha256": item["sha256"],
                        "rows": item["rows"]}

    report_root = out
    campaign = {
        "schema": SCHEMA, "phase": phase, "status": "frozen_pending_gate",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "root": str(ROOT),
        "report_root": str(report_root), "eval_root": str(report_root / "evaluations"),
        "run_root": str(ROOT / "runs/rr_rolewise_v1"),
        "data_root": str(DATA),
        "train_path": str(DATA / "train.jsonl"),
        "dev_path": str(ROOT / "data/rr_surface_v3_SC_o20261022/dev_seen.jsonl"),
        "source_manifest_path": str(ROOT / "reports/RR_SURFACE_V1_20261020/EXPECTED_SOURCES_MANIFEST.json"),
        "probes": probes,
        "learning_rates": {"rule": "iGSM one-pass rates of this scale and source; not re-selected",
                           "source": "DESIGN_ROLEWISE_4SCALE.json", "values": LRS, "aux_lr": AUX_LR},
        "hosts": {host_class: HOSTS[host_class]} if host_class else HOSTS,
        "pairing": "both optimizers of a unit run on the claiming host class",
        "wandb_entity": "wenbinwang248-nanyang-technological-university-singapore",
        "wandb_project": "Muon Tail-end Reasoning",
        "wandb_group": "rr-rolewise-130m-%s" % phase.lower(),
        "gate_path": str(report_root / "EXECUTION_GATE.json"),
        "units": units, "cells": cells, "reused_units": [],
        "design": "DESIGN_ROLEWISE_4SCALE.json",
        "amendment": "AMENDMENT_ROLEWISE_20261202.md",
        "rolewise": {
            "rule": "maximal feasible layer subset",
            "name_plan_sha256": manifest["rolewise_name_plan_sha256"],
            "primary_families": manifest["full_contrast_families"],
            "secondary_families": manifest["original_rule_subset"],
            "moved_fraction": manifest["moved_fraction"],
            "probe_units": {"trained": "<family>/G2_trained_pairs",
                            "heldout": "<family>/G2_heldout_pairs"},
            "contrast": "D = G2_trained_pairs - G2_heldout_pairs per optimizer; "
                        "report D(Muon) - D(AdamW) with a two-way cluster bootstrap "
                        "over families and blocks, 2000 draws, seed 20261121",
        },
        "runtime": {"dir": str(CODE),
                    "derived_from": str(ROOT / "scripts/rr_surface_v4_e1s_20261021"),
                    "provenance": str(CODE / "RUNTIME_PROVENANCE.json"),
                    "provenance_sha256": sha(CODE / "RUNTIME_PROVENANCE.json"),
                    "change": 'surface_contract.py: PROTOCOL -> "RR-rolewise-v1"'},
        "code_files": [{"path": str(CODE / n), "sha256": sha(CODE / n)}
                       for n in ("train_surface.py", "run_e1.py", "worker_e1.py",
                                 "surface_eval_e1.py", "surface_contract.py")],
        "data_files": [{"path": str(DATA / "manifest.json"), "sha256": sha(DATA / "manifest.json")},
                       {"path": str(DATA / "train.jsonl"), "sha256": sha(DATA / "train.jsonl")},
                       {"path": str(DATA / "family_surface_plan.json"),
                        "sha256": sha(DATA / "family_surface_plan.json")},
                       {"path": str(DATA / "eval_plan.json"),
                        "sha256": sha(DATA / "eval_plan.json")}],
    }
    return campaign


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["SMOKE", "E1"])
    ap.add_argument("--host-class", choices=sorted(HOSTS))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--gate", type=Path, help="write EXECUTION_GATE.json for a registered campaign")
    ap.add_argument("--host-classes", default="")
    args = ap.parse_args()

    if args.gate:
        cpath = args.gate / "CAMPAIGN.json"
        campaign = json.loads(cpath.read_text(encoding="utf-8"))
        gate = {"status": "pass", "campaign_sha256": sha(cpath), "phase": campaign["phase"],
                "time": datetime.datetime.now(datetime.timezone.utc).timestamp(),
                "smoke_passed_host_classes": [h for h in args.host_classes.split(",") if h],
                "evidence": [
                    {"path": str(DATA / "manifest.json"), "sha256": sha(DATA / "manifest.json")},
                ]}
        gp = Path(campaign["gate_path"])
        if gp.exists():
            raise FileExistsError("refusing to overwrite %s" % gp)
        gp.parent.mkdir(parents=True, exist_ok=True)
        gp.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"gate": str(gp), "campaign_sha256": gate["campaign_sha256"],
                          "smoke_passed_host_classes": gate["smoke_passed_host_classes"]}))
        return 0

    if not args.phase or not args.out:
        ap.error("--phase and --out are required unless --gate is given")
    out = args.out
    cpath = out / "CAMPAIGN.json"
    if cpath.exists():
        raise FileExistsError("a registered campaign is never rewritten: %s" % cpath)
    campaign = build(args.phase, out, args.host_class)
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluations").mkdir(exist_ok=True)
    (out / "workers").mkdir(exist_ok=True)
    cpath.write_text(json.dumps(campaign, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"campaign": str(cpath), "sha256": sha(cpath), "phase": campaign["phase"],
                      "units": len(campaign["units"]), "cells": len(campaign["cells"]),
                      "steps": campaign["cells"][0]["steps"],
                      "primary_families": len(campaign["rolewise"]["primary_families"])}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
