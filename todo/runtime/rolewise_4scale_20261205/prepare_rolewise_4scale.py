"""Register (freeze) the role-wise iGSM arm at one of the larger scales: 300M, 520M or 1.2B.

DESIGN_ROLEWISE_4SCALE.json: per scale 16 cells = sources A and M x {adamw, muon} x four blocks (rotations k0 and k2
crossed with order seeds 20261021 and 20261022); the iGSM one-pass learning rates of the scale and source, NOT
re-selected; the iGSM main-experiment protocol of the scale (682 steps of 64, tf32, the ten E1 evaluation steps).

Data: data/rr_rolewise_v1, the audited compilation the 130M campaign trained on (protocol RR-rolewise-v1). Nothing is
compiled here. The two role-wise panels ride inside probe_G2.jsonl as the probe units <family>/G2_trained_pairs and
<family>/G2_heldout_pairs, which the scale evaluator reports per unit like any other.

Runtime: this directory. It is the scale-study stack that the E1X4 4-scale extension runs (RR-surface-v5-SCALE) with
surface_contract.py replaced by the registered role-wise contract of the 130M campaign, byte-identical; see
TRAINER_CODE_SHA256.json (rolewise_contract) and RUNTIME_PROVENANCE.json.

A smoke is two cells (M source, both optimizers, 0.3 x the registered rate, block k0-o21, 4 steps, scored at 2 and 4),
the shape of the E1X4 smokes, so that the unmodified smoke_summary_e1.py reads it.

A campaign file is never rewritten once registered. This refuses to overwrite one.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path("/research/nfs_liu_1736/wang.21020/Muon_reasoning")
CODE = Path(__file__).resolve().parent
DATA = ROOT / "data/rr_rolewise_v1"
ROTATIONS = (0, 2)
SEEDS = (20261021, 20261022)
EVAL_STEPS = [20, 30, 45, 70, 100, 150, 220, 320, 460, 682]
HORIZON = 682
AUX_LR = 3e-5
# DESIGN_ROLEWISE_4SCALE.json training.learning_rates.values; not re-selected
LR_TABLE = {
    "300m": {"A": {"adamw": 3e-4, "muon": 1e-3}, "M": {"adamw": 1e-5, "muon": 1e-4}},
    "520m": {"A": {"adamw": 3e-5, "muon": 1e-3}, "M": {"adamw": 1e-5, "muon": 3e-4}},
    "1.2b": {"A": {"adamw": 3e-5, "muon": 1e-3}, "M": {"adamw": 1e-5, "muon": 1e-4}},
}
HOSTS = {
    "h100": {"hostname": "ece-cnc197130s.coeit.osu.edu", "gpus": [0, 1, 2, 3], "min_free_to_claim": 1,
             "python": "/local/scratch/wang.21020/Muon_reasoning/venv/bin/python"},
    "h200": {"hostname": "ece-drf95318s.coeit.osu.edu", "gpus": [4, 5, 6, 7], "min_free_to_claim": 1,
             "python": "/local/scratch2/wang.21020/Muon_reasoning/venv/bin/python"},
}
CODE_NAMES = ("train_surface.py", "surface_contract.py", "surface_symbols.py", "TRAINER_CODE_SHA256.json",
              "RUNTIME_PROVENANCE.json", "worker_e1.py", "surface_eval_scale_opfix.py", "run_e1.py",
              "smoke_summary_e1.py", "prepare_rolewise_4scale.py", "gate_rolewise_4scale.py",
              "rolewise_smoke_check.py", "prune_complete_cells.py", "reuse/optim.py", "reuse/optim_e4c.py",
              "reuse/fantastic_loader.py", "reuse/protocol.py")


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def entry(p):
    return {"path": str(p), "sha256": sha(p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("SMOKE", "E1"), required=True)
    ap.add_argument("--size", choices=sorted(LR_TABLE), required=True)
    ap.add_argument("--source-manifest", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--host", choices=sorted(HOSTS), required=True)
    ap.add_argument("--microbatch", type=int, default=0, help="0 = 4 at 1.2b, 16 below")
    args = ap.parse_args()
    if (args.report / "CAMPAIGN.json").exists():
        raise FileExistsError("a registered campaign is never rewritten: %s" % args.report)

    data = read(DATA / "manifest.json")
    assert data["protocol"] == "RR-rolewise-v1" and data["status"] == "pass", (data["protocol"], data["status"])
    assert data["no_training_row_contains_a_held_out_pair"] is True and data["all_probe_gold_official_verified"] is True
    for rotation in ROTATIONS:
        for seed in SEEDS:
            meta = data["schedules"]["schedule_k%d_s%d" % (rotation, seed)]
            assert meta["steps"] == HORIZON and meta["rotation"] == rotation and meta["seed"] == seed, meta
    # The contract requires --train and --dev to be the manifest's own paths; check here, at registration, that
    # they are the files the 130M campaign registered and that their bytes are the manifest's.
    train_path, dev_path = Path(data["train"]["path"]), Path(data["dev"]["path"])
    assert train_path.resolve() == (DATA / data["files"]["train"]["path"]).resolve(), train_path
    assert sha(train_path) == data["train"]["sha256"] == data["files"]["train"]["sha256"], train_path
    assert dev_path.resolve() == (ROOT / "data/rr_surface_v3_SC_o20261022/dev_seen.jsonl").resolve(), dev_path
    assert sha(dev_path) == data["dev"]["sha256"], dev_path
    sources = read(args.source_manifest)["sources"]
    for label in ("A", "M"):
        assert Path(sources[label]["path"]).exists(), sources[label]["path"]
    host = dict(HOSTS[args.host], microbatch=args.microbatch or (4 if args.size == "1.2b" else 16))
    cells, units = [], []

    def cell(s, o, lr, rotation, seed, unit, steps, eval_steps, smoke):
        key = "schedule_k%d_s%d" % (rotation, seed)
        cid = "rolewise-%s-%s-%s-k%d-o%d%s" % (args.size, s, o, rotation, seed % 100, "-smoke" if smoke else "")
        item = data["files"][key]
        assert sha(DATA / item["path"]) == item["sha256"], key
        cells.append({
            "id": cid, "unit": unit, "source": s, "source_path": sources[s]["path"], "size": args.size,
            "optimizer": o, "main_lr": lr, "aux_lr": AUX_LR, "rotation": rotation, "order_seed": seed,
            "schedule": item["path"], "schedule_sha256": item["sha256"],
            "steps": steps, "schedule_total_steps": HORIZON, "eval_steps": eval_steps,
            "worker_eval_steps": list(eval_steps), "matmul_precision": "tf32",
            "run_dir": str(args.run_root / cid)})
        return cid

    if args.phase == "SMOKE":
        ids = [cell("M", o, LR_TABLE[args.size]["M"][o] * 0.3, ROTATIONS[0], SEEDS[0], "M-smoke", 4, [2, 4], True)
               for o in ("adamw", "muon")]
        units.append({"id": "M-smoke", "cells": ids, "launch_order": 0})
    else:
        for s in ("A", "M"):
            for rotation in ROTATIONS:
                for seed in SEEDS:
                    unit = "%s-k%d-o%d" % (s, rotation, seed % 100)
                    ids = [cell(s, o, LR_TABLE[args.size][s][o], rotation, seed, unit, HORIZON, list(EVAL_STEPS), False)
                           for o in ("adamw", "muon")]
                    units.append({"id": unit, "cells": ids, "launch_order": len(units)})
    assert len({c["id"] for c in cells}) == len(cells) == (2 if args.phase == "SMOKE" else 16)

    probes = {}
    for name in ("M", "G1", "G2"):
        item = data["files"]["probe_%s" % name]
        assert sha(DATA / item["path"]) == item["sha256"], name
        probes[name] = {"path": str(DATA / item["path"]), "sha256": item["sha256"], "rows": item["rows"]}
    used = sorted({c["schedule"] for c in cells})
    data_files = [DATA / "manifest.json", DATA / "eval_plan.json", DATA / "family_surface_plan.json",
                  *(DATA / ("probe_%s.jsonl" % p) for p in ("M", "G1", "G2")), *(DATA / u for u in used),
                  train_path, dev_path, args.source_manifest]
    tag = "rolewise-%s" % args.size
    campaign = {
        "schema": "rr-surface-v5-scale-campaign", "extension": "ROLEWISE_4SCALE", "phase": args.phase,
        "size": args.size, "status": "frozen_pending_gate",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "root": str(ROOT), "report_root": str(args.report), "eval_root": str(args.report / "evaluations"),
        "run_root": str(args.run_root), "data_root": str(DATA),
        "train_path": str(train_path), "dev_path": str(dev_path),
        "source_manifest_path": str(args.source_manifest), "trainer_protocol": "RR-surface-v5-SCALE",
        "evaluator": "surface_eval_scale_opfix.py", "probes": probes,
        "learning_rates": {"rule": "iGSM one-pass rates of this scale and source; not re-selected",
                           "source": "DESIGN_ROLEWISE_4SCALE.json", "values": LR_TABLE[args.size], "aux_lr": AUX_LR},
        "hosts": {args.host: host},
        "pairing": "both optimizers of a unit run on the campaign's single host class",
        "wandb_mode": "offline",
        "wandb_entity": "wenbinwang248-nanyang-technological-university-singapore",
        "wandb_project": "Muon Tail-end Reasoning", "wandb_group": "%s-%s" % (tag, args.phase.lower()),
        "gate_path": str(args.report / "EXECUTION_GATE.json"), "units": units, "cells": cells,
        "design": "DESIGN_ROLEWISE_4SCALE.json",
        "amendment": ["AMENDMENT_ROLEWISE_20261202.md", "AMENDMENT_ROLEWISE_4SCALE_20261205.md"],
        "rolewise": {
            "rule": "maximal feasible layer subset",
            "name_plan_sha256": data["rolewise_name_plan_sha256"],
            "primary_families": data["full_contrast_families"],
            "secondary_families": data["original_rule_subset"],
            "moved_fraction": data["moved_fraction"],
            "probe_units": {"trained": "<family>/G2_trained_pairs", "heldout": "<family>/G2_heldout_pairs"},
            "contrast": "D = G2_trained_pairs - G2_heldout_pairs per optimizer; report D(Muon) - D(AdamW) with a "
                        "two-way cluster bootstrap over families and blocks, 2000 draws, seed 20261121",
        },
        "checkpoints": "deleted by prune_complete_cells.py once the cell is complete and every registered "
                       "evaluation step passed; AMENDMENT_ROLEWISE_4SCALE_20261205.md",
        "runtime": {"dir": str(CODE), "provenance": str(CODE / "RUNTIME_PROVENANCE.json"),
                    "provenance_sha256": sha(CODE / "RUNTIME_PROVENANCE.json")},
        "code_files": [entry(CODE / n) for n in CODE_NAMES], "data_files": [entry(p) for p in data_files],
    }
    args.report.mkdir(parents=True, exist_ok=True)
    (args.report / "CAMPAIGN.json").write_text(json.dumps(campaign, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"campaign": str(args.report / "CAMPAIGN.json"), "sha256": sha(args.report / "CAMPAIGN.json"),
                      "size": args.size, "phase": args.phase, "host": args.host, "microbatch": host["microbatch"],
                      "cells": [(c["id"], c["main_lr"]) for c in cells]}))


if __name__ == "__main__":
    main()
