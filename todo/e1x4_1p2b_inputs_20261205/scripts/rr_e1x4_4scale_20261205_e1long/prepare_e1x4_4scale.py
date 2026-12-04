"""Register (freeze) the E1X4 4-scale extension at one size and one budget (2x = E1long, 4x = E1x4).

DESIGN_E1X4_4SCALE.json (registered 2026-11-21): the 130M E1X4 question at 300M, 520M and 1.2B, sources A and M,
blocks rotations k0 and k2 of order seed 20261022, learning rates not retuned (the 682-step selected values).

What this tool builds: one campaign of 8 cells per (size, budget) -- sources x {adamw, muon} x blocks -- each a copy
of the frozen V5 scale-study cell of the same (source, optimizer) with only the schedule (E1long / E1x4 data),
steps = horizon, evaluation steps, rotation, id, unit and run directory changed. Data, probes, evaluator, trainer and
code are the frozen scale-study stack (RR-surface-v5-SCALE) that already ran 682-step cells at these sizes.

The 1x cells are not re-run: they are the main-experiment cells of the same blocks (DESIGN, cells.reused_not_rerun).
Spectral arms are registered only after an E4F spectral decision exists; this tool covers adamw and muon only.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path("/research/nfs_liu_1736/wang.21020/Muon_reasoning")
CODE = Path(__file__).resolve().parent
SEED = 20261022
BLOCKS = ((0, SEED), (2, SEED))
EVAL_STEPS = [20, 30, 45, 70, 100, 150, 220, 320, 460, 682, 1000, 1364, 2000]
BUDGETS = {"RR-surface-v4-E1long": "e1long", "RR-surface-v4-E1x4": "e1x4"}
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


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def entry(p):
    return {"path": str(p), "sha256": sha(p)}


def lr_tag(lr):
    return f"{lr:.0e}".replace("e-0", "e-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("SMOKE", "E1"), required=True)
    ap.add_argument("--size", choices=sorted(LR_TABLE), required=True)
    ap.add_argument("--data-root", type=Path, required=True, help="rr_surface_v4_E1long or rr_surface_v4_E1x4")
    ap.add_argument("--source-manifest", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True, help="probe_S.jsonl of the LR-selection panel (recorded only)")
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--host", choices=sorted(HOSTS), default="h100")
    ap.add_argument("--microbatch", type=int, default=0, help="0 = 4 at 1.2b, 16 below")
    args = ap.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    data = read(args.data_root / "manifest.json")
    budget = BUDGETS[data["protocol"]]
    assert data["status"] == "pass", data["status"]
    sources = read(args.source_manifest)["sources"]
    host = dict(HOSTS[args.host], microbatch=args.microbatch or (4 if args.size == "1.2b" else 16))
    tag = f"rrsurf-{budget}-{args.size}"
    horizon = data["schedules"][f"schedule_k0_s{SEED}"]["steps"]
    assert {k["steps"] for k in data["schedules"].values()} == {horizon}, "schedules disagree on horizon"
    full = [s for s in EVAL_STEPS if s < horizon] + [horizon]
    cells, units = [], []

    def cell(s, o, lr, rotation, unit, steps, eval_steps):
        key = f"schedule_k{rotation}_s{SEED}"
        cid = f"{tag}{'-smoke' if args.phase == 'SMOKE' else ''}-{s}-{o}-lr{lr_tag(lr)}-k{rotation}-o{SEED % 100}"
        c = {"id": cid, "unit": unit, "source": s, "source_path": sources[s]["path"], "size": args.size,
             "optimizer": o, "main_lr": lr, "aux_lr": 3e-5, "rotation": rotation, "order_seed": SEED,
             "schedule": data["files"][key]["path"], "schedule_sha256": data["files"][key]["sha256"],
             "steps": steps, "schedule_total_steps": horizon, "eval_steps": eval_steps,
             "worker_eval_steps": list(eval_steps), "matmul_precision": "tf32",
             "run_dir": str(args.run_root / cid)}
        cells.append(c)
        return cid

    if args.phase == "SMOKE":
        ids = [cell("M", o, LR_TABLE[args.size]["M"][o] * 0.3, 0, "M-smoke", 4, [2, 4]) for o in ("adamw", "muon")]
        units.append({"id": "M-smoke", "cells": ids, "launch_order": 0})
    else:
        for rotation, _seed in BLOCKS:
            for s in ("A", "M"):
                unit = f"{s}-k{rotation}-o{SEED % 100}"
                ids = [cell(s, o, LR_TABLE[args.size][s][o], rotation, unit, horizon, full) for o in ("adamw", "muon")]
                units.append({"id": unit, "cells": ids, "launch_order": len(units)})
    assert len({c["id"] for c in cells}) == len(cells) == (2 if args.phase == "SMOKE" else 8)
    used = sorted({c["schedule"] for c in cells})
    names = ("train_surface.py", "surface_contract.py", "surface_symbols.py", "TRAINER_CODE_SHA256.json",
             "worker_e1.py", "surface_eval_scale_opfix.py", "run_e1.py", "smoke_summary_e1.py",
             "prepare_e1x4_4scale.py", "gate_e1x4_4scale.py", "reuse/optim.py", "reuse/optim_e4c.py",
             "reuse/fantastic_loader.py", "reuse/protocol.py")
    data_files = [args.data_root / "manifest.json", args.data_root / "eval_plan.json",
                  *(args.data_root / f"probe_{p}.jsonl" for p in ("M", "G1", "G2")),
                  *(args.data_root / u for u in used), Path(data["train"]["path"]), Path(data["dev"]["path"]),
                  args.source_manifest, args.panel, args.panel.parent / "manifest.json"]
    campaign = {
        "schema": "rr-surface-v5-scale-campaign", "extension": "E1X4_4SCALE", "phase": args.phase, "size": args.size,
        "budget": budget, "status": "frozen_pending_gate",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "root": str(ROOT), "report_root": str(args.report), "eval_root": str(args.report / "evaluations"),
        "run_root": str(args.run_root), "data_root": str(args.data_root),
        "train_path": data["train"]["path"], "dev_path": data["dev"]["path"],
        "source_manifest_path": str(args.source_manifest), "trainer_protocol": "RR-surface-v5-SCALE",
        "evaluator": "surface_eval_scale_opfix.py",
        "probes": {p: {"path": str(args.data_root / f"probe_{p}.jsonl"), "sha256": data["files"][f"probe_{p}"]["sha256"],
                       "rows": data["files"][f"probe_{p}"]["rows"]} for p in ("M", "G1", "G2")},
        "selection_panel": entry(args.panel), "lr_table": LR_TABLE[args.size],
        "lr_rule": "DESIGN_E1X4_4SCALE.json learning_rates: the 682-step selected values, not retuned for longer budgets",
        "hosts": {args.host: host}, "wandb_mode": "offline",
        "wandb_entity": "wenbinwang248-nanyang-technological-university-singapore",
        "wandb_project": "Muon Tail-end Reasoning", "wandb_group": f"{tag}-{args.phase.lower()}",
        "gate_path": str(args.report / "EXECUTION_GATE.json"), "units": units, "cells": cells,
        "code_files": [entry(CODE / n) for n in names], "data_files": [entry(p) for p in data_files],
    }
    args.report.mkdir(parents=True)
    (args.report / "CAMPAIGN.json").write_text(json.dumps(campaign, indent=2) + "\n")
    print(json.dumps({"campaign": str(args.report / "CAMPAIGN.json"), "sha256": sha(args.report / "CAMPAIGN.json"),
                      "budget": budget, "horizon": horizon, "eval_steps": full,
                      "cells": [(c["id"], c["main_lr"]) for c in cells]}))


if __name__ == "__main__":
    main()
