"""Register (freeze) one VarTrace-v2 name-role-stability campaign at 130m, M source (Muon-pretrained checkpoint).
Same trainer, optimizer partition, schedule rule, LRs and evaluation steps as the VarTrace v1 130m E1; each cell names
its own data directory (world x regime, compiled by vt2_generate.py). Phases:
  SMOKE  4 steps, both optimizers, world 0 / random regime, one host class (scored at steps 2 and 4 on 8 rows/panel)
  MAIN   units in launch order: (world 0..2) x (fixed, maps8, random) at the v1 130m M-source LRs (AdamW 3e-5,
         Muon 3e-4), then the LR check on world 0 for fixed and random at x1/3 and x3 of both LRs; a unit pairs AdamW
         and Muon so the pair always runs on one host type. World w uses schedule rotation w, order seed 20261022.
The evaluator (vt2_eval.py) scores M, G1, G2, SW, CF at every evaluation step and panel S at the final step.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path("/research/nfs_liu_1736/wang.21020/Muon_reasoning")
CODE = Path(__file__).resolve().parent
EVAL_STEPS = [20, 30, 45, 70, 100, 150, 220, 320, 460]
SEED = 20261022
REGIMES = ("fixed", "maps8", "random")
# VarTrace v1 130m LR decision (reports/RR_VARTRACE_V1_20261024/130m/decision/LR_DECISION.json)
LR = {"adamw": 3e-5, "muon": 3e-4}
LR_CHECK = {"x1/3": {"adamw": 1e-5, "muon": 1e-4}, "x3": {"adamw": 1e-4, "muon": 1e-3}}
PANELS = ("M", "G1", "G2", "SW", "CF", "S")
HOSTS = {"h200": {"hostname": "ece-drf95318s.coeit.osu.edu", "gpus": [4, 5, 6, 7], "min_free_to_claim": 1,
                  "microbatch": 64, "python": "/local/scratch2/wang.21020/Muon_reasoning/venv/bin/python"},
         "h100": {"hostname": "ece-cnc197130s.coeit.osu.edu", "gpus": [0, 1, 2, 3], "min_free_to_claim": 1,
                  "microbatch": 32, "python": "/local/scratch/wang.21020/Muon_reasoning/venv/bin/python"}}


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
    ap.add_argument("--phase", choices=("SMOKE", "MAIN"), required=True)
    ap.add_argument("--hosts", required=True, help="comma-separated host classes")
    ap.add_argument("--data-root", type=Path, required=True, help="directory holding w0, w1, w2")
    ap.add_argument("--source-manifest", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--smoke-tag", default="")
    ap.add_argument("--wandb-mode", choices=("online", "offline"), default="online")
    args = ap.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    hosts = {h: HOSTS[h] for h in args.hosts.split(",")}
    sources = read(args.source_manifest)["sources"]
    cells, units, data_files = [], [], set()

    def cell(world, regime, opt, lr, unit, steps, eval_steps, **extra):
        data = args.data_root / f"w{world}" / regime
        man = read(data / "manifest.json")
        audit = read(data / "DATA_AUDIT.json")
        assert audit["status"] == "pass" and audit["manifest_sha256"] == sha(data / "manifest.json"), data
        assert man["design"]["world"] == world and man["design"]["regime"] == regime
        key = f"schedule_k{world}_s{SEED}"
        horizon = man["schedules"][key]["steps"]
        prefix = "rrvt2-130m-" + (f"smoke{args.smoke_tag}-" if args.phase == "SMOKE" else "")
        cid = f"{prefix}w{world}-{regime}-M-{opt}-lr{lr_tag(lr)}"
        probes = {p: {"path": str(data / f"probe_{p}.jsonl"), "sha256": man["files"][f"probe_{p}"]["sha256"],
                      "rows": man["files"][f"probe_{p}"]["rows"]} for p in PANELS}
        cells.append({"id": cid, "unit": unit, "source": "M", "source_path": sources["M"]["path"], "size": "130m",
                      "optimizer": opt, "main_lr": lr, "aux_lr": 3e-5, "world": world, "regime": regime,
                      "rotation": world, "order_seed": SEED, "data_root": str(data), "train_path": man["train"]["path"],
                      "dev_path": man["dev"]["path"], "probes": probes, "schedule": man["files"][key]["path"],
                      "schedule_sha256": man["files"][key]["sha256"], "steps": steps, "schedule_total_steps": horizon,
                      "eval_steps": eval_steps, "worker_eval_steps": eval_steps, "matmul_precision": "tf32",
                      "run_dir": str(args.run_root / cid),
                      "role_predictability": man["design"]["stability"]["mean_role_predictability"], **extra})
        data_files.update([data / "manifest.json", data / "eval_plan.json", data / "DATA_AUDIT.json",
                           data / man["files"][key]["path"], Path(man["train"]["path"]), Path(man["dev"]["path"]),
                           *(Path(p["path"]) for p in probes.values())])
        return cid, horizon

    if args.phase == "SMOKE":
        ids = [cell(0, "random", o, LR[o], "smoke", 4, [2, 4])[0] for o in ("adamw", "muon")]
        units.append({"id": "smoke", "cells": ids, "launch_order": 0})
    else:
        for world in range(3):
            for regime in REGIMES:
                unit = f"w{world}-{regime}"
                ids = []
                for o in ("adamw", "muon"):
                    horizon = read(args.data_root / f"w{world}" / regime / "manifest.json")["schedules"][
                        f"schedule_k{world}_s{SEED}"]["steps"]
                    ids.append(cell(world, regime, o, LR[o], unit, horizon, EVAL_STEPS + [horizon],
                                    lr_role="main")[0])
                units.append({"id": unit, "cells": ids, "launch_order": len(units)})
        for regime in ("fixed", "random"):
            for factor, lrs in LR_CHECK.items():
                unit = f"w0-{regime}-lr{factor.replace('/', '_')}"
                ids = [cell(0, regime, o, lrs[o], unit, 682, EVAL_STEPS + [682], lr_role=f"check {factor}")[0]
                       for o in ("adamw", "muon")]
                units.append({"id": unit, "cells": ids, "launch_order": len(units)})
    assert len({c["id"] for c in cells}) == len(cells)
    code = [CODE / n for n in ("train_surface.py", "surface_contract.py", "TRAINER_CODE_SHA256.json", "vt_task.py",
                               "vt_generate.py", "vt2_generate.py", "vt2_audit.py", "vt2_eval.py", "worker_vt2.py",
                               "run_vt2.py", "prepare_vt2_campaign.py", "gate_vt2.py", "smoke_summary_vt.py",
                               "reuse/optim.py", "reuse/optim_e4c.py", "reuse/fantastic_loader.py", "reuse/protocol.py")]
    campaign = {
        "schema": "rr-vartrace-v2-campaign", "phase": args.phase, "size": "130m", "task": "vartrace",
        "study": "RR-vartrace-v2-stability", "status": "frozen_pending_gate",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "root": str(ROOT), "report_root": str(args.report), "eval_root": str(args.report / "evaluations"),
        "run_root": str(args.run_root), "data_root": str(args.data_root), "evaluator": "vt2_eval.py",
        "source_manifest_path": str(args.source_manifest), "trainer_protocol": "RR-surface-v5-SCALE",
        "lrs": LR, "lr_check": LR_CHECK, "hosts": hosts, "wandb_mode": args.wandb_mode,
        "wandb_entity": "wenbinwang248-nanyang-technological-university-singapore",
        "wandb_project": "Muon Tail-end Reasoning", "wandb_group": f"rr-vt2-130m-{args.phase.lower()}",
        "gate_path": str(args.report / "EXECUTION_GATE.json"), "units": units, "cells": cells,
        "code_files": [entry(p) for p in code],
        "data_files": [entry(p) for p in sorted(data_files | {args.source_manifest})],
    }
    args.report.mkdir(parents=True)
    (args.report / "CAMPAIGN.json").write_text(json.dumps(campaign, indent=2) + "\n")
    print(json.dumps({"campaign": str(args.report / "CAMPAIGN.json"), "sha256": sha(args.report / "CAMPAIGN.json"),
                      "units": len(units), "cells": [(c["id"], c["main_lr"]) for c in cells]}))


if __name__ == "__main__":
    main()
