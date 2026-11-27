"""Register (freeze) one VarTrace E1 campaign (second task; same trainer, optimizer partition and schedule rules as
the RR-surface E1 study). Phases:
  SMOKE  4 steps, both optimizers, M source, rotation k0 (scored at steps 2 and 4 on 8 rows per panel)
  LR     per source x optimizer, the iGSM 130m E1-setting LR times {1/10, 1/3, 1, 3} (rotation k0, order seed
         20261022); a unit pairs AdamW and Muon at one grid position; every weight step is kept, so the selected
         point is also the k0-o22 block
  E1     selected LR per source x optimizer on the listed (rotation, order seed) blocks; one unit per (source, block)
The evaluator (vt_eval.py) scores M, G1, G2, CF at the worker's steps and panel S at the final step.
Selection: select_lr_scale.py (namex/bothx unit-macro mean on S, eligible if final G1 family-macro >= 90%).
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path("/home/wenbin/Muon_reasoning")
CODE = Path(__file__).resolve().parent
EVAL_STEPS = [20, 30, 45, 70, 100, 150, 220, 320, 460]
GRID = (0.1, 0.3, 1.0, 3.0)
SEED = 20261022
# iGSM E1-setting LRs at 130m (reports/RR_SURFACE_V4_E1S_20261021/e1lr/S/E1_SETTING_LRS.json, 2026-10-22)
BASE_LR = {"A/adamw": 3e-4, "A/muon": 3e-3, "M/adamw": 3e-5, "M/muon": 3e-4}
HOSTS = {"a100": {"hostname": "alibaba-10", "gpus": [0, 1, 2, 3, 4, 5, 6, 7], "microbatch": 8, "min_free_to_claim": 1,
                  "python": "/home/wenbin/Muon_reasoning/venv/bin/python"},
         "a800": {"hostname": "bitahub-a21617039966203904476569", "gpus": [0, 1, 2, 3], "min_free_to_claim": 1,
                  "python": "/home/wenbin/Muon_reasoning/venv/bin/python"},
         "h200": {"hostname": "ece-drf95318s.coeit.osu.edu", "gpus": [4, 5, 6, 7], "min_free_to_claim": 1,
                  "python": "/local/scratch2/wang.21020/Muon_reasoning/venv/bin/python"}}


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


def snap(x):
    exp = int(f"{x:.0e}".split("e")[1])
    mant = x / 10 ** exp
    return float(f"{1 if mant < 2 else 3 if mant < 6 else 10}e{exp}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("SMOKE", "LR", "E1"), required=True)
    ap.add_argument("--size", required=True)
    ap.add_argument("--host", choices=sorted(HOSTS), default="a800")
    ap.add_argument("--microbatch", type=int, required=True)
    ap.add_argument("--matmul-precision", choices=("fp32", "tf32"), required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--source-manifest", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--decision", type=Path)
    ap.add_argument("--blocks", default="2:20261022,0:20261021,2:20261021")
    ap.add_argument("--extend", default="")
    ap.add_argument("--smoke-tag", default="")
    ap.add_argument("--wandb-mode", choices=("online", "offline"), default="offline")
    args = ap.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    data = read(args.data_root / "manifest.json")
    audit = read(args.data_root / "DATA_AUDIT.json")
    assert audit["status"] == "pass" and audit["manifest_sha256"] == sha(args.data_root / "manifest.json")
    sources = read(args.source_manifest)["sources"]
    horizon = data["schedules"][f"schedule_k0_s{SEED}"]["steps"]
    host = {args.host: {**HOSTS[args.host], "microbatch": args.microbatch}}
    tag = f"vt1-{args.size.replace('.', 'p')}"
    cells, units = [], []

    def cell(s, o, lr, rotation, seed, unit, steps, eval_steps, worker_eval_steps, **extra):
        key = f"schedule_k{rotation}_s{seed}"
        prefix = f"rr{tag}-" + (f"smoke{args.smoke_tag}-" if args.phase == "SMOKE" else "lr-" if args.phase == "LR" else "")
        cid = f"{prefix}{s}-{o}-lr{lr_tag(lr)}-k{rotation}-o{seed % 100}"
        cells.append({"id": cid, "unit": unit, "source": s, "source_path": sources[s]["path"], "size": args.size,
                      "optimizer": o, "main_lr": lr, "aux_lr": 3e-5, "rotation": rotation, "order_seed": seed,
                      "schedule": data["files"][key]["path"], "schedule_sha256": data["files"][key]["sha256"],
                      "steps": steps, "schedule_total_steps": horizon, "eval_steps": eval_steps,
                      "worker_eval_steps": worker_eval_steps, "matmul_precision": args.matmul_precision,
                      "run_dir": str(args.run_root / cid), **extra})
        return cid

    full = EVAL_STEPS + [horizon]
    if args.phase == "SMOKE":
        ids = [cell("M", o, BASE_LR[f"M/{o}"], 0, SEED, "M-smoke", 4, [2, 4], [2, 4]) for o in ("adamw", "muon")]
        units.append({"id": "M-smoke", "cells": ids, "launch_order": 0})
    elif args.phase == "LR":
        if args.extend:
            for item in args.extend.split(","):
                case, lr = item.split(":")
                s, o = case.split("/")
                unit = f"{s}-{o}-ext{lr}"
                units.append({"id": unit, "launch_order": len(units),
                              "cells": [cell(s, o, float(lr), 0, SEED, unit, horizon, full, full, grid_position="ext")]})
        else:
            for gi in (2, 1, 3, 0):
                for s in ("M", "A"):
                    unit = f"{s}-g{gi}"
                    ids = [cell(s, o, snap(BASE_LR[f"{s}/{o}"] * GRID[gi]), 0, SEED, unit, horizon, full, full,
                                grid_position=gi) for o in ("adamw", "muon")]
                    units.append({"id": unit, "cells": ids, "launch_order": len(units)})
    else:
        decision = read(args.decision)["decision"]
        for b in args.blocks.split(","):
            rotation, seed = (int(x) for x in b.split(":"))
            for s in ("M", "A"):
                unit = f"{s}-k{rotation}-o{seed % 100}"
                ids = [cell(s, o, float(decision[f"{s}/{o}"]["best_lr"]), rotation, seed, unit, horizon, full, full)
                       for o in ("adamw", "muon")]
                units.append({"id": unit, "cells": ids, "launch_order": len(units)})
    code = [CODE / n for n in ("train_surface.py", "surface_contract.py", "TRAINER_CODE_SHA256.json", "vt_task.py",
                               "vt_generate.py", "vt_audit.py", "vt_eval.py", "worker_e1.py", "run_e1.py",
                               "prepare_vt_campaign.py", "gate_vt.py", "select_lr_scale.py", "reuse/optim.py",
                               "reuse/optim_e4c.py", "reuse/fantastic_loader.py", "reuse/protocol.py")]
    used = sorted({c["schedule"] for c in cells})
    data_files = [args.data_root / "manifest.json", args.data_root / "eval_plan.json", args.data_root / "DATA_AUDIT.json",
                  *(args.data_root / f"probe_{p}.jsonl" for p in ("M", "G1", "G2", "CF", "S")),
                  *(args.data_root / u for u in used), Path(data["train"]["path"]), Path(data["dev"]["path"]),
                  args.source_manifest]
    if args.decision:
        data_files.append(args.decision)
    campaign = {
        "schema": "rr-vartrace-v1-campaign", "phase": args.phase, "size": args.size, "task": "vartrace",
        "status": "frozen_pending_gate", "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "root": str(ROOT), "report_root": str(args.report), "eval_root": str(args.report / "evaluations"),
        "run_root": str(args.run_root), "data_root": str(args.data_root), "evaluator": "vt_eval.py",
        "train_path": data["train"]["path"], "dev_path": data["dev"]["path"],
        "source_manifest_path": str(args.source_manifest), "trainer_protocol": "RR-surface-v5-SCALE",
        "probes": {p: {"path": str(args.data_root / f"probe_{p}.jsonl"), "sha256": data["files"][f"probe_{p}"]["sha256"],
                       "rows": data["files"][f"probe_{p}"]["rows"]} for p in ("M", "G1", "G2", "CF", "S")},
        "base_lrs": BASE_LR, "lr_grid_factors": list(GRID), "hosts": host, "wandb_mode": args.wandb_mode,
        "wandb_entity": "wenbinwang248-nanyang-technological-university-singapore",
        "wandb_project": "Muon Tail-end Reasoning", "wandb_group": f"rr-{tag}-{args.phase.lower()}",
        "gate_path": str(args.report / "EXECUTION_GATE.json"), "units": units, "cells": cells,
        "code_files": [entry(p) for p in code], "data_files": [entry(p) for p in data_files],
    }
    args.report.mkdir(parents=True)
    (args.report / "CAMPAIGN.json").write_text(json.dumps(campaign, indent=2) + "\n")
    print(json.dumps({"campaign": str(args.report / "CAMPAIGN.json"), "sha256": sha(args.report / "CAMPAIGN.json"),
                      "units": len(units), "cells": [(c["id"], c["main_lr"]) for c in cells]}))


if __name__ == "__main__":
    main()
