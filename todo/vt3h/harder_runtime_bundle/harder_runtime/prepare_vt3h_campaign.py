"""DERIVED REGISTRAR (2026-12-03) -- harder VarTrace coverage variant, query depth 6-9.

Derived from prepare_b2_vt2_campaign.py by make_vt3h_registrar.py. Exactly two identity strings
differ, so a harder-variant campaign can never be mistaken for a registered v3 coverage campaign:

    study   RR-vartrace-v3-coverage  ->  RR-vartrace-v3-harder-depth6_9
    prefix  rrvt3                    ->  rrvt3h   (so cell ids read rrvt3h-300m-w0-anchor_unc-...)

The data it registers is compiled by vt3h_generate.py --family-offset 16; see
scripts/rr_vartrace_v3_harder_20261203/RUNTIME_PROVENANCE.json and DESIGN_VT3H_20261203.json.
The trainer, evaluator, schedule rule, probe set and gate are unchanged.

Original docstring follows.
"""
"""Register (freeze) one campaign of the four-scale extensions of BioFacts, TwoHop, GSM-Symbolic or the VarTrace
coverage variant (designs DESIGN_BIOFACTS_TWOHOP_4SCALE.json, DESIGN_GSMS_4SCALE.json, DESIGN_VT3_4SCALE.json).

The campaign layout, the cell fields and the phases are those of the existing registration scripts of these tasks
(prepare_bfth12h_campaign.py, prepare_gsms12_campaign.py, prepare_vt3_campaign.py); the model scale, the host class
and the learning rates are parameters here instead of constants. Trainer, worker, driver and evaluator are the
unchanged files of --code-dir. Learning rates and grids are read from the design file.

Phases
  biofacts / twohop / gsms
    SMOKE  4 steps, both optimizers, M source, rotation 0 (scored at steps 2 and 4)
    GRID   rotation 0, order seed 20261022: the grid of the design per (source, optimizer); unit g pairs the g-th
           AdamW and Muon learning rate
    GRIDX  one more grid point beyond an edge optimum (--extra source/optimizer=lr ...), one cell per unit
    MAIN   rotations 1, 2, 3 at the selected learning rates (--decision); the selected grid cell is block k0
  vt3 (one source per campaign, --sources A or M)
    SMOKE  4 steps, both optimizers, world 0 / perm_cov
    MAIN   (world 0..2) x (anchor_cov, perm_cov), then (world 0..2) x (anchor_unc, perm_unc); world w uses schedule
           rotation w, order seed 20261022; a unit pairs AdamW and Muon
Cells marked "export": true are the one block per setting whose final model is exported (never for gsms: its
licence forbids releasing derived models). W&B runs offline. Refuses to overwrite.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

EVAL_STEPS = [20, 30, 45, 70, 100, 150, 220, 320, 460]
SEED = 20261022
REGIMES = (("anchor_cov", "perm_cov"), ("anchor_unc", "perm_unc"))
REUSE = ("reuse/optim.py", "reuse/optim_e4c.py", "reuse/fantastic_loader.py", "reuse/protocol.py")
TASKS = {
    "biofacts": {"prefix": "rrbf", "study": "RR-biofacts", "manifest_task": "biofacts", "panels": ("M", "R", "Q", "U"),
                 "evaluator": "bf_eval.py", "experiment": "BIOFACTS",
                 "code": ("train_surface.py", "surface_contract.py", "TRAINER_CODE_SHA256.json", "vt_task.py",
                          "vt_generate.py", "bf_generate.py", "bf_audit.py", "bf_eval.py", "worker_vt2.py", "run_vt2.py",
                          "gate_vt2.py", "smoke_summary_vt.py", "select_lr_bf.py")},
    "twohop": {"prefix": "rrth", "study": "RR-twohop", "manifest_task": "twohop", "panels": ("M", "H1", "H2", "C", "X"),
               "evaluator": "bf_eval.py", "experiment": "TWOHOP",
               "code": ("train_surface.py", "surface_contract.py", "TRAINER_CODE_SHA256.json", "vt_task.py",
                        "vt_generate.py", "th_generate.py", "th_audit.py", "bf_eval.py", "worker_vt2.py", "run_vt2.py",
                        "gate_vt2.py", "smoke_summary_vt.py", "select_lr_bf.py")},
    "gsms": {"prefix": "rrgs", "study": "RR-gsm_symbolic_pilot", "manifest_task": "gsm_symbolic_pilot",
             "panels": ("M", "G1", "G2", "S"), "evaluator": "bf_eval.py", "experiment": "GSMS",
             "code": ("train_surface.py", "surface_contract.py", "TRAINER_CODE_SHA256.json", "gsms_dsl.py",
                      "gsms_compile.py", "gsms_audit.py", "bf_eval.py", "worker_vt2.py", "run_vt2.py", "gate_vt2.py",
                      "smoke_summary_vt.py", "select_lr_bf.py")},
    "vt3": {"prefix": "rrvt3h", "study": "RR-vartrace-v3-harder-depth6_9", "panels": ("M", "G1", "G2", "SW", "CF", "S"),
            "evaluator": "vt2_eval.py", "experiment": "VT3",
            "code": ("train_surface.py", "surface_contract.py", "TRAINER_CODE_SHA256.json", "vt_task.py", "vt_generate.py",
                     "vt2_generate.py", "vt3_generate.py", "vt3_audit.py", "vt2_eval.py", "worker_vt2.py", "run_vt2.py",
                     "gate_vt2.py", "smoke_summary_vt.py")},
}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def entry(p):
    return {"path": str(p), "sha256": sha(p)}


def lr_tag(lr):
    return f"{lr:.0e}".replace("e-0", "e-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=tuple(TASKS), required=True)
    ap.add_argument("--size", required=True)
    ap.add_argument("--phase", choices=("SMOKE", "PILOT", "GRID", "GRIDX", "MAIN"), required=True)
    ap.add_argument("--design", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--code-dir", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="task data directory (vt3: the directory holding w0, w1, w2)")
    ap.add_argument("--source-manifest", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--host-class", required=True)
    ap.add_argument("--hostname", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--microbatch", type=int, required=True)
    ap.add_argument("--sources", default="M,A")
    ap.add_argument("--decision", type=Path)
    ap.add_argument("--extra", nargs="*", default=[], help="GRIDX points as source/optimizer=lr")
    ap.add_argument("--smoke-tag", default="")
    args = ap.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    task = TASKS[args.task]
    design = read(args.design)
    tag = args.size.replace(".", "p")
    sources = read(args.source_manifest)["sources"]
    wanted = args.sources.split(",")
    cells, units, data_files = [], [], set()
    smoke = f"smoke{args.smoke_tag}-" if args.phase == "SMOKE" else ""

    def audited(data):
        man = read(data / "manifest.json")
        audit = read(data / "DATA_AUDIT.json")
        assert audit["status"] == "pass" and audit["manifest_sha256"] == sha(data / "manifest.json"), data
        return man

    def add(data, man, cid, unit, source, opt, lr, rotation, steps, eval_steps, **extra):
        key = f"schedule_k{rotation}_s{SEED}"
        horizon = man["schedules"][key]["steps"]
        steps = steps or horizon
        eval_steps = eval_steps or EVAL_STEPS + [horizon]
        probes = {p: {"path": str(data / f"probe_{p}.jsonl"), "sha256": man["files"][f"probe_{p}"]["sha256"],
                      "rows": man["files"][f"probe_{p}"]["rows"]} for p in task["panels"]}
        cells.append({"id": cid, "unit": unit, "source": source, "source_path": sources[source]["path"], "size": args.size,
                      "optimizer": opt, "main_lr": lr, "aux_lr": 3e-5, "rotation": rotation, "order_seed": SEED,
                      "data_root": str(data), "train_path": man["train"]["path"], "dev_path": man["dev"]["path"],
                      "probes": probes, "schedule": man["files"][key]["path"], "schedule_sha256": man["files"][key]["sha256"],
                      "steps": steps, "schedule_total_steps": horizon, "eval_steps": eval_steps,
                      "worker_eval_steps": eval_steps, "matmul_precision": "tf32", "run_dir": str(args.run_root / cid),
                      **extra})
        data_files.update([data / "manifest.json", data / "eval_plan.json", data / "DATA_AUDIT.json",
                           data / man["files"][key]["path"], Path(man["train"]["path"]), Path(man["dev"]["path"]),
                           *(Path(p["path"]) for p in probes.values())])
        return cid

    if args.task == "vt3":
        assert args.phase in ("SMOKE", "PILOT", "MAIN") and len(wanted) == 1
        s = wanted[0]
        lrs = {o: design["learning_rates"]["values"][args.size][s][o] for o in ("adamw", "muon")}
        extra_top = {"lrs": lrs}

        def vt3(world, regime, opt, unit, steps=None, eval_steps=None, **extra):
            data = args.data / f"w{world}" / regime
            man = audited(data)
            assert man["design"]["world"] == world and man["design"]["regime"] == regime
            cid = f"{task["prefix"]}-{tag}-{smoke}w{world}-{regime}-{s}-{opt}-lr{lr_tag(lrs[opt])}"
            return add(data, man, cid, unit, s, opt, lrs[opt], world, steps, eval_steps, world=world, regime=regime,
                       role_predictability=man["design"]["stability"]["mean_role_predictability"], **extra)

        if args.phase == "SMOKE":
            units.append({"id": "smoke", "launch_order": 0,
                          "cells": [vt3(0, "perm_cov", o, "smoke", 4, [2, 4]) for o in ("adamw", "muon")]})
        elif args.phase == "PILOT":
            units.append({"id": "w0-anchor_unc", "launch_order": 0,
                          "cells": [vt3(0, "anchor_unc", o, "w0-anchor_unc", lr_role="main")
                                    for o in ("adamw", "muon")]})
        else:
            for block in REGIMES:
                for world in range(3):
                    for regime in block:
                        unit = f"w{world}-{regime}"
                        ids = [vt3(world, regime, o, unit, lr_role="main", export=(world == 0)) for o in ("adamw", "muon")]
                        units.append({"id": unit, "cells": ids, "launch_order": len(units)})
    else:
        grids = design["learning_rate_selection"]["grids"]
        grid = grids[args.task][args.size] if args.task in grids else grids[args.size]
        extra_top = {"lr_grid": grid}
        man = audited(args.data)
        assert man["design"]["task"] == task["manifest_task"]
        exportable = args.task != "gsms"

        def one(source, opt, lr, rotation, unit, steps=None, eval_steps=None, **extra):
            cid = f"{task['prefix']}-{tag}-{smoke}{source}-{opt}-lr{lr_tag(lr)}-k{rotation}-o{SEED % 100}"
            return add(args.data, man, cid, unit, source, opt, lr, rotation, steps, eval_steps, **extra)

        if args.phase == "SMOKE":
            ids = [one("M", o, grid[f"M/{o}"][1], 0, "smoke", 4, [2, 4]) for o in ("adamw", "muon")]
            units.append({"id": "smoke", "cells": ids, "launch_order": 0})
        elif args.phase == "GRID":
            n = len(grid["M/adamw"])
            for g in sorted(range(n), key=lambda g: (abs(g - (n - 1) / 2), g)):     # centre of the grid first
                for s in [s for s in ("M", "A") if s in wanted]:
                    unit = f"{s}-grid{g}-k0"
                    ids = [one(s, o, grid[f"{s}/{o}"][g], 0, unit, lr_role=f"grid{g}") for o in ("adamw", "muon")]
                    units.append({"id": unit, "cells": ids, "launch_order": len(units)})
        elif args.phase == "GRIDX":
            assert args.extra
            for item in args.extra:
                case, lr = item.split("=")
                s, o = case.split("/")
                unit = f"{s}-{o}-gridx-lr{lr_tag(float(lr))}-k0"
                units.append({"id": unit, "cells": [one(s, o, float(lr), 0, unit, lr_role="grid extension")],
                              "launch_order": len(units)})
        else:
            decision = read(args.decision)
            assert not decision["extend"], decision["extend"]
            for rotation in (1, 2, 3):
                for s in [s for s in ("M", "A") if s in wanted]:
                    unit = f"{s}-main-k{rotation}"
                    ids = [one(s, o, decision["selected"][f"{s}/{o}"], rotation, unit, lr_role="selected",
                               export=(exportable and rotation == 1)) for o in ("adamw", "muon")]
                    units.append({"id": unit, "cells": ids, "launch_order": len(units)})
    assert len({c["id"] for c in cells}) == len(cells) and cells
    code = [args.code_dir / n for n in task["code"] + REUSE] + [Path(__file__).resolve()]
    extras = [args.source_manifest, args.design] + ([args.decision] if args.decision else [])
    campaign = {
        "schema": "rr-vartrace-v2-campaign", "phase": args.phase, "size": args.size,
        "task": task.get("manifest_task", "vartrace"), "study": task["study"], "status": "frozen_pending_gate",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "root": str(args.root), "report_root": str(args.report), "eval_root": str(args.report / "evaluations"),
        "run_root": str(args.run_root), "data_root": str(args.data), "evaluator": task["evaluator"],
        "source_manifest_path": str(args.source_manifest), "trainer_protocol": "RR-surface-v5-SCALE", **extra_top,
        "hosts": {args.host_class: {"hostname": args.hostname, "gpus": [int(g) for g in args.gpus.split(",")],
                                    "min_free_to_claim": 1, "microbatch": args.microbatch, "python": args.python}},
        "wandb_mode": "offline", "wandb_entity": "wenbinwang248-nanyang-technological-university-singapore",
        "wandb_project": "Muon Tail-end Reasoning", "wandb_group": f"{task['prefix']}-{tag}-{args.phase.lower()}",
        "gate_path": str(args.report / "EXECUTION_GATE.json"), "units": units, "cells": cells,
        "code_files": [entry(p) for p in code],
        "data_files": [entry(p) for p in sorted(data_files) + extras],
        "b2": {"experiment": task["experiment"], "task": args.task, "size": args.size, "stage": args.phase,
               "sources": wanted, "design": entry(args.design)},
    }
    args.report.mkdir(parents=True)
    (args.report / "CAMPAIGN.json").write_text(json.dumps(campaign, indent=2) + "\n")
    print(json.dumps({"campaign": str(args.report / "CAMPAIGN.json"), "sha256": sha(args.report / "CAMPAIGN.json"),
                      "units": len(units), "cells": [(c["id"], c["main_lr"]) for c in cells]}))


if __name__ == "__main__":
    main()
