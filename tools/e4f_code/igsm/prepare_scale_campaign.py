"""Register (freeze) one RR-surface-v5 scale-study campaign: the E1 design at a larger OptimizerStudy checkpoint.

Data, probes and schedules are the frozen E1s registration (levels 10240/512/128/32, 682 steps, batch 64); only the
pretrained sources change (OptimizerStudy {adamw,muon}_<size>_4, registered in a per-size source manifest), and
training matmuls run in TF32 with SDPA attention (FP32 storage, master weights and optimizer states; evaluation is the
unchanged FP32 eager procedure). Phases:
  SMOKE  4 steps, both optimizers, M source, rotation k0 (evaluated at steps 2 and 4 on 8 rows per panel)
  LR     per source x optimizer, the 130m E1-setting LR times {1/10, 1/3, 1, 3} on rotation k0, order seed 20261022;
         one unit per (source, grid position) pairs AdamW and Muon; weights kept at every evaluation step so the
         selected point is also the k0-o22 block of the E1 comparison
  E1     selected LR per source x optimizer, the listed (rotation, order seed) blocks; one unit per (source, block)
Selection (select_lr_scale.py): panel S (stage-4b selection maps, disjoint from the G2 report maps and G1/G2 parents)
at the final step, score = mean of namex and bothx unit-macro official accuracy, eligible if final G1 family-macro
>= 90%; best at a grid end -> one more half-decade on that side. Refuses to overwrite.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path("/home/wenbin/Muon_reasoning")
CODE = Path(__file__).resolve().parent
V3 = ROOT / "scripts/rr_surface_v3_20261021"
V4S = ROOT / "scripts/rr_surface_v4_e1s_20261021"
LR2 = ROOT / "reports/RR_SURFACE_V3_LR2_20261021"
E1_LRS = ROOT / "reports/RR_SURFACE_V4_E1S_20261021/e1lr/S/E1_SETTING_LRS.json"
EVAL_STEPS = [20, 30, 45, 70, 100, 150, 220, 320, 460]
GRID = (0.1, 0.3, 1.0, 3.0)
SEED = 20261022
HOSTS = {"a100": {"hostname": "alibaba-10", "gpus": [0, 1, 2, 3, 4, 5, 6, 7], "microbatch": 8, "min_free_to_claim": 1,
                  "python": "/home/wenbin/Muon_reasoning/venv/bin/python"},
         "a800": {"hostname": "bitahub-a21617039966203904476569", "gpus": [0, 1, 2, 3], "microbatch": 4,
                  "min_free_to_claim": 1, "python": "/home/wenbin/Muon_reasoning/venv/bin/python"},
         "h200": {"hostname": "ece-drf95318s.coeit.osu.edu", "gpus": [4, 5, 6, 7], "microbatch": 64,
                  "min_free_to_claim": 1, "python": "/local/scratch2/wang.21020/Muon_reasoning/venv/bin/python"}}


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
    """Round to the {1, 3} x 10^k grid used by every LR search of the project."""
    exp = int(f"{x:.0e}".split("e")[1])
    mant = x / 10 ** exp
    return float(f"{1 if mant < 2 else 3 if mant < 6 else 10}e{exp}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("SMOKE", "LR", "E1"), required=True)
    ap.add_argument("--size", required=True, help="checkpoint size tag, e.g. 1.2b")
    ap.add_argument("--host", choices=sorted(HOSTS), default="a800")
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True, help="probe_S.jsonl of the LR-selection panel")
    ap.add_argument("--source-manifest", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--decision", type=Path, help="E1 phase: LR decision JSON written by select_lr_scale.py")
    ap.add_argument("--blocks", default="2:20261022,0:20261021,2:20261021",
                    help="E1 phase: rotation:order_seed blocks (k0-o22 comes from the LR phase)")
    ap.add_argument("--extend", default="", help="LR phase extension only, e.g. A/adamw:1e-3 (best at a grid end)")
    ap.add_argument("--smoke-tag", default="")
    ap.add_argument("--microbatch", type=int, help="override the host microbatch (a100: chosen per size)")
    ap.add_argument("--wandb-mode", choices=("online", "offline"), default="offline")
    args = ap.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    data = read(args.data_root / "manifest.json")
    sources = read(args.source_manifest)["sources"]
    base = read(E1_LRS)
    base_lr = {case: float(v["selected_lr"]) for case, v in base["decision"].items()}
    horizon = data["schedules"][f"schedule_k0_s{SEED}"]["steps"]
    host = {args.host: {**HOSTS[args.host], **({"microbatch": args.microbatch} if args.microbatch else {})}}
    tag = f"v5{args.size.replace('.', 'p')}"
    cells, units = [], []

    def cell(s, o, lr, rotation, seed, unit, steps, eval_steps, worker_eval_steps, **extra):
        key = f"schedule_k{rotation}_s{seed}"
        prefix = f"rrsurf-{tag}-" + (f"smoke{args.smoke_tag}-" if args.phase == "SMOKE" else
                                    "lr-" if args.phase == "LR" else "")
        cid = f"{prefix}{s}-{o}-lr{lr_tag(lr)}-k{rotation}-o{seed % 100}"
        c = {"id": cid, "unit": unit, "source": s, "source_path": sources[s]["path"], "size": args.size,
             "optimizer": o, "main_lr": lr, "aux_lr": 3e-5, "rotation": rotation, "order_seed": seed,
             "schedule": data["files"][key]["path"], "schedule_sha256": data["files"][key]["sha256"],
             "steps": steps, "schedule_total_steps": horizon, "eval_steps": eval_steps,
             "worker_eval_steps": worker_eval_steps, "matmul_precision": "tf32",
             "run_dir": str(args.run_root / cid), **extra}
        cells.append(c)
        return cid

    full = EVAL_STEPS + [horizon]
    if args.phase == "SMOKE":
        ids = [cell("M", o, base_lr[f"M/{o}"] * 0.3 if args.size != "130m" else base_lr[f"M/{o}"], 0, SEED,
                    "M-smoke", 4, [2, 4], [2, 4]) for o in ("adamw", "muon")]
        units.append({"id": "M-smoke", "cells": ids, "launch_order": 0})
    elif args.phase == "LR":
        if args.extend:
            for item in args.extend.split(","):
                case, lr = item.split(":")
                s, o = case.split("/")
                unit = f"{s}-{o}-ext{lr}"
                units.append({"id": unit, "launch_order": len(units),
                              "cells": [cell(s, o, float(lr), 0, SEED, unit, horizon, full, [horizon],
                                             grid_position="ext", base_lr=base_lr[case])]})
        else:
            # launch order: the two grid centres (x1/3, x1) first, then the ends, sources alternating
            for gi in (2, 1, 3, 0):
                for s in ("M", "A"):
                    unit = f"{s}-g{gi}"
                    ids = [cell(s, o, snap(base_lr[f"{s}/{o}"] * GRID[gi]), 0, SEED, unit, horizon, full, [horizon],
                                grid_position=gi, base_lr=base_lr[f"{s}/{o}"]) for o in ("adamw", "muon")]
                    units.append({"id": unit, "cells": ids, "launch_order": len(units)})
    else:
        decision = read(args.decision)["decision"]
        for b in args.blocks.split(","):
            rotation, seed = (int(x) for x in b.split(":"))
            for s in ("M", "A"):
                unit = f"{s}-k{rotation}-o{seed % 100}"
                ids = [cell(s, o, float(decision[f"{s}/{o}"]["best_lr"]), rotation, seed, unit, horizon, full,
                            [horizon]) for o in ("adamw", "muon")]
                units.append({"id": unit, "cells": ids, "launch_order": len(units)})
    code = [CODE / n for n in ("train_surface.py", "surface_contract.py", "surface_symbols.py",
                               "TRAINER_CODE_SHA256.json", "worker_e1.py", "surface_eval_scale.py",
                               "surface_eval_scale_opfix.py", "eval_s_panel_opfix.py", "eval_s_panel.py", "run_e1.py", "prepare_scale_campaign.py", "gate_scale.py",
                               "select_lr_scale.py", "reuse/optim.py", "reuse/optim_e4c.py",
                               "reuse/fantastic_loader.py", "reuse/protocol.py")]
    code += [V4S / "compile_e1.py", V3 / "surface_compile_v3.py", V3 / "surface_symbols.py"]
    code += [Path(e["path"]) for e in read(LR2 / "CAMPAIGN.json")["code_files"] if "/rr_surface_v3_20261021/" not in e["path"]]
    used = sorted({c["schedule"] for c in cells})
    data_files = [args.data_root / "manifest.json", args.data_root / "eval_plan.json",
                  *(args.data_root / f"probe_{p}.jsonl" for p in ("M", "G1", "G2")),
                  *(args.data_root / u for u in used), Path(data["train"]["path"]), Path(data["dev"]["path"]),
                  args.source_manifest, E1_LRS, args.panel, args.panel.parent / "manifest.json"]
    if args.decision:
        data_files.append(args.decision)
    campaign = {
        "schema": "rr-surface-v5-scale-campaign", "phase": args.phase, "size": args.size,
        "status": "frozen_pending_gate", "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "root": str(ROOT), "report_root": str(args.report), "eval_root": str(args.report / "evaluations"),
        "run_root": str(args.run_root), "data_root": str(args.data_root),
        "train_path": data["train"]["path"], "dev_path": data["dev"]["path"],
        "source_manifest_path": str(args.source_manifest), "trainer_protocol": "RR-surface-v5-SCALE",
        "probes": {p: {"path": str(args.data_root / f"probe_{p}.jsonl"), "sha256": data["files"][f"probe_{p}"]["sha256"],
                       "rows": data["files"][f"probe_{p}"]["rows"]} for p in ("M", "G1", "G2")},
        "selection_panel": entry(args.panel), "base_lrs_130m_e1_setting": base_lr, "lr_grid_factors": list(GRID),
        "selection_rule": ("per source x optimizer over the grid: highest mean of the namex and bothx unit-macro official "
                           "accuracy on panel S at the final step, eligible if final G1 family-macro >= 90%; if the best "
                           "is at a grid end, extend one more half-decade on that side"),
        "hosts": host, "wandb_mode": args.wandb_mode, "evaluator": "surface_eval_scale_opfix.py",
        "wandb_entity": "wenbinwang248-nanyang-technological-university-singapore",
        "wandb_project": "Muon Tail-end Reasoning", "wandb_group": f"rr-surface-{tag}-{args.phase.lower()}",
        "gate_path": str(args.report / "EXECUTION_GATE.json"), "units": units, "cells": cells,
        "code_files": [entry(p) for p in code], "data_files": [entry(p) for p in data_files],
    }
    args.report.mkdir(parents=True)
    (args.report / "CAMPAIGN.json").write_text(json.dumps(campaign, indent=2) + "\n")
    print(json.dumps({"campaign": str(args.report / "CAMPAIGN.json"), "sha256": sha(args.report / "CAMPAIGN.json"),
                      "units": len(units), "cells": [(c["id"], c["main_lr"]) for c in cells]}))


if __name__ == "__main__":
    main()
