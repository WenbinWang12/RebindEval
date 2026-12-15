"""Register (freeze) one E4F campaign: one task, one scale, one stage, one block (DESIGN_E4F.json).

Every campaign is a copy of the frozen main-experiment campaign of that task and scale (the template: its data,
probes, sources, evaluator and every other campaign-level field), with new cells. A cell is a copy of a template
cell of the same source with only the arm fields, block, schedule, id, unit and run directory changed.

Stages
  components   the component arms (default: all 18) x sources on one block; one unit per source
  spectral_lr  spectral p = 0.5 and p = 1 x sources x learning-rate grid on block k0-o22
               (--factors of the selected Muon learning rate, or --lrs for an extension round)
  spectral     spectral_p0 at the Muon learning rate, and spectral_p05 / spectral_p1 at the learning rate of
               --decision, on one block (on block k0-o22 only spectral_p0: the selected grid cells are that
               block's p05 / p1 runs)
  smoke        four steps, M source: component arm ffn_every3 and spectral p = 0.5 (evaluated at steps 2 and 4)
Learning rates come from DESIGN_E4F.json (learning_rates.selected). All evaluation steps are scored by the worker,
so scored weight files are deleted as the run ends. W&B runs offline. Refuses to overwrite.
"""
import argparse
import copy
import datetime
import hashlib
import json
from pathlib import Path

ARMS = ("none", "q", "k", "v", "o", "qk", "vo", "attn", "gate", "up", "down", "ffn_every3", "even_layers",
        "attn_down", "gate_up", "ffn", "vo_ffn", "all")
SPECTRAL_P = {"spectral_p0": 0.0, "spectral_p05": 0.5, "spectral_p1": 1.0}
TAG = {"vartrace": "vt", "igsm": "igsm"}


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


def snap(lr):
    """Nearest point of the {1, 3} x 10^k grid."""
    exp = int(f"{lr:.0e}".split("e")[1])
    cands = [10.0 ** exp, 3 * 10.0 ** exp, 10.0 ** (exp + 1), 3 * 10.0 ** (exp - 1)]
    best = min(cands, key=lambda c: abs(c / lr - 1))
    return float(f"{best:.0e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", type=Path, required=True)
    ap.add_argument("--task", choices=sorted(TAG), required=True)
    ap.add_argument("--size", required=True)
    ap.add_argument("--stage", choices=("components", "spectral_lr", "spectral", "smoke"), required=True)
    ap.add_argument("--block", required=True, help="rotation:order_seed, e.g. 0:20261022")
    ap.add_argument("--template", type=Path, required=True, help="frozen main-experiment CAMPAIGN.json of this task and scale")
    ap.add_argument("--code-dir", type=Path, required=True, help="E4F code directory of this task")
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--host-class", required=True)
    ap.add_argument("--hostname", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--microbatch", type=int, required=True)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--sources", default="M,A")
    ap.add_argument("--factors", default="0.1,0.3,1,3")
    ap.add_argument("--lrs", default="", help="spectral_lr extension: 'A/spectral_p1:3e-5,M/spectral_p05:1e-3'")
    ap.add_argument("--decision", type=Path)
    args = ap.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    design = read(args.design)
    lr_table = design["learning_rates"]["selected"][args.task][args.size]
    shares = {a: design["component_arms"]["arms"][a]["share"] for a in ARMS}
    template = read(args.template)
    assert template.get("size", args.size) == args.size, "template is for another scale"
    rotation, seed = (int(x) for x in args.block.split(":"))
    data_root = Path(template["data_root"])
    data = read(data_root / "manifest.json")
    sched = data["files"][f"schedule_k{rotation}_s{seed}"]
    block = f"k{rotation}-o{seed % 100}"
    base = {}
    for s in args.sources.split(","):
        found = [c for c in template["cells"] if c["source"] == s]
        assert found, f"no template cell for source {s}"
        base[s] = found[0]
    precisions = {c.get("matmul_precision", "fp32") for c in template["cells"]}
    assert len(precisions) == 1
    precision = precisions.pop()
    full = sorted(base[args.sources.split(",")[0]]["eval_steps"])
    horizon = base[args.sources.split(",")[0]]["steps"]
    assert horizon == 682 and full[-1] == 682
    tag = f"e4f-{TAG[args.task]}-{args.size.replace('.', 'p')}"
    cells = []

    def cell(source, arm, unit, lr=None, label=None, steps=horizon, evals=None):
        t = base[source]
        c = {k: t[k] for k in ("source", "source_path", "aux_lr") if k in t}
        if "size" in t:
            c["size"] = t["size"]
        name = f"{tag}-{'smoke-' if args.stage == 'smoke' else ''}{source}-{label or arm}-{block}"
        if args.stage == "smoke":
            name += f"-{args.host_class}"
        c.update(id=name, unit=unit, arm=arm, rotation=rotation, order_seed=seed, schedule=sched["path"],
                 schedule_sha256=sched["sha256"], steps=steps, schedule_total_steps=horizon,
                 eval_steps=evals or full, worker_eval_steps=evals or full, matmul_precision=precision,
                 run_dir=str(args.run_root / name), template_cell=t["id"])
        if arm in SPECTRAL_P:
            c.update(optimizer="spectral", main_lr=lr, spectral_power=SPECTRAL_P[arm], spectral_anneal_steps=0,
                     mechanism_family="spectral")
        else:
            c.update(mechanism_family="component", muon_share=shares[arm])
            if arm == "none":
                c.update(optimizer="adamw", main_lr=lr_table[source]["adamw"])
            elif arm == "all":
                c.update(optimizer="muon", main_lr=lr_table[source]["muon"])
            else:
                c.update(optimizer="muon", main_lr=lr_table[source]["muon"], muon_components=arm,
                         adamw_hidden_lr=lr_table[source]["adamw"])
        cells.append(c)
        return name

    units = []
    sources = args.sources.split(",")
    if args.stage == "components":
        arms = args.arms.split(",")
        assert set(arms) <= set(ARMS) and len(set(arms)) == len(arms)
        for s in sources:
            unit = f"{s}-{block}"
            units.append({"id": unit, "cells": [cell(s, a, unit) for a in arms], "launch_order": len(units)})
    elif args.stage == "spectral_lr":
        assert (rotation, seed) == (0, 20261022), "the learning-rate grid runs on block k0-o22"
        wanted = {}
        if args.lrs:
            for item in args.lrs.split(","):
                case, lr = item.split(":")
                wanted.setdefault(case, []).append(float(lr))
        else:
            for s in sources:
                for arm in ("spectral_p05", "spectral_p1"):
                    wanted[f"{s}/{arm}"] = [snap(lr_table[s]["muon"] * float(f)) for f in args.factors.split(",")]
        for case, lrs in sorted(wanted.items()):
            s, arm = case.split("/")
            assert arm in ("spectral_p05", "spectral_p1") and len(set(lrs)) == len(lrs)
            for lr in lrs:
                unit = f"{s}-{arm}-lr{lr:g}"
                units.append({"id": unit, "cells": [cell(s, arm, unit, lr=lr, label=f"{arm}-lr{lr:g}")],
                              "launch_order": len(units)})
    elif args.stage == "spectral":
        decision = read(args.decision)["decision"] if (rotation, seed) != (0, 20261022) else None
        for s in sources:
            unit = f"{s}-{block}"
            ids = [cell(s, "spectral_p0", unit, lr=lr_table[s]["muon"])]
            if decision is not None:
                for arm in ("spectral_p05", "spectral_p1"):
                    d = decision[f"{s}/{arm}"]
                    if d["final"]:
                        ids.append(cell(s, arm, unit, lr=d["best_lr"]))
            units.append({"id": unit, "cells": ids, "launch_order": len(units)})
    else:
        unit = "M-smoke"
        ids = [cell("M", "ffn_every3", unit, steps=4, evals=[2, 4]),
               cell("M", "spectral_p05", unit, lr=lr_table["M"]["muon"], steps=4, evals=[2, 4])]
        units.append({"id": unit, "cells": ids, "launch_order": 0})
    assert len({c["id"] for c in cells}) == len(cells)

    template_code = Path(next(e["path"] for e in template["code_files"] if Path(e["path"]).name == "train_surface.py")).parent
    code_files = []
    for e in template["code_files"]:
        p = Path(e["path"])
        if template_code in p.parents:
            local = args.code_dir / p.relative_to(template_code)
            if local.is_file():
                code_files.append(entry(local))
        else:
            code_files.append(entry(p))            # code outside the scale-study directory, unchanged
    for extra in (args.code_dir / "TRAINER_CODE_SHA256.json", Path(__file__).resolve()):
        if str(extra) not in {e["path"] for e in code_files}:
            code_files.append(entry(extra))
    data_files = [entry(e["path"]) for e in template["data_files"]]
    have = {e["path"] for e in data_files}
    for extra in (data_root / sched["path"], args.design, args.template, *([args.decision] if args.decision else [])):
        if str(extra) not in have:
            data_files.append(entry(extra))
            have.add(str(extra))
    camp = copy.deepcopy(template)
    for stale in ("base_lrs", "lr_grid_factors", "status"):
        camp.pop(stale, None)
    camp.update(phase="SMOKE" if args.stage == "smoke" else "E4F", status="frozen_pending_gate",
                created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                report_root=str(args.report), eval_root=str(args.report / "evaluations"), run_root=str(args.run_root),
                gate_path=str(args.report / "EXECUTION_GATE.json"), units=units, cells=cells,
                hosts={args.host_class: {"hostname": args.hostname, "gpus": [int(g) for g in args.gpus.split(",")],
                                         "min_free_to_claim": 1, "python": args.python, "microbatch": args.microbatch}},
                wandb_mode="offline", wandb_group=f"rr-{tag}-{args.stage}", code_files=code_files, data_files=data_files,
                e4f={"task": args.task, "size": args.size, "stage": args.stage, "block": block, "rotation": rotation,
                     "order_seed": seed, "design": entry(args.design), "template_campaign": entry(args.template),
                     "learning_rates": lr_table, "matmul_precision": precision,
                     "decision": entry(args.decision) if args.decision else None})
    args.report.mkdir(parents=True)
    (args.report / "CAMPAIGN.json").write_text(json.dumps(camp, indent=2) + "\n")
    print(json.dumps({"campaign": str(args.report / "CAMPAIGN.json"), "sha256": sha(args.report / "CAMPAIGN.json"),
                      "cells": len(cells), "units": len(units),
                      "arms": sorted({(c["arm"], c["optimizer"], c["main_lr"], c.get("adamw_hidden_lr")) for c in cells}, key=str)}))


if __name__ == "__main__":
    main()
