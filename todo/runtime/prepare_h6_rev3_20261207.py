"""Register (freeze) the spectral arms of the E1X4 4-scale extension at one size: budget 4x only.

DESIGN_E1X4_4SCALE.json: spectral_p05 and spectral_p1 run at 1x and 4x. The 1x cells are the E4F spectral cells
of the same blocks and are not re-run. This tool registers the 4x cells (design: cells.new_per_scale.spectral_4x),
"registered only after that decision exists": the learning rates are read from the iGSM
E4F_SPECTRAL_LR_DECISION.json of the same scale, given by --decision, and from nowhere else.

What it builds: one campaign per size on the E1x4 data contract (2,728 steps) --
  sources x {spectral_p05, spectral_p1} x blocks (rotations k0 and k2 of order seed 20261022),
at most 8 cells, each the cell prepare_e1x4_4scale.py writes for adamw/muon at 4x with only the optimizer
(spectral), the learning rate (the decision's), the exponent, the arm, id, unit and run directory changed.

An arm whose decision is not final has no learning rate. DESIGN_E4F.json, spectral_arms.learning_rate: "If no
point is eligible the case is reported as unresolved and its arm is not run on the other blocks." Such a
(source, arm) is listed under "unresolved" in the campaign and gets no cell; nothing is substituted for it.

The trainer, worker, driver, evaluator, gate and smoke summary are the registered E1x4 budget stack given by
--stack, unmodified; its worker already passes --spectral-power and --spectral-anneal-steps for optimizer
"spectral". This file registers and does nothing else; it lives outside the stack, and both it and the
decision file are entered in the campaign's frozen inputs, so the worker refuses to run if either changes.

SMOKE: two cells at most, the resolved arms of one source (M if it has any), block k0-o22, 0.3 x the decided
rate, 4 steps, scored at steps 2 and 4 -- the shape of the adamw/muon smokes of this stack.

Usage (from anywhere):
  python -I prepare_e1x4_4scale_spectral.py --phase SMOKE|E1 --size 300m --stack <.../rr_e1x4_4scale_20261205_e1x4>
      --data-root <.../rr_surface_v4_E1x4> --source-manifest <EXPECTED_SOURCES_300m.json> --panel <probe_S.jsonl>
      --decision <E4F_SPECTRAL_LR_DECISION.json> --report <new dir> --run-root <dir> --host h200
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path("/gemini/user/private/RebindEval-frozen/e1x4_1p2b_h100x_20261205")
SEED = 20261022
BLOCKS = ((0, SEED), (2, SEED))
EVAL_STEPS = [20, 30, 45, 70, 100, 150, 220, 320, 460, 682, 1000, 1364, 2000]
PROTOCOL = "RR-surface-v4-E1x4"          # spectral arms are registered at 4x only
ARMS = (("spectral_p05", 0.5), ("spectral_p1", 1.0))
SIZES = ("300m", "520m", "1.2b")
HOSTS = {
    "h100": {"hostname": "ece-cnc197130s.coeit.osu.edu", "gpus": [0, 1, 2, 3], "min_free_to_claim": 1,
             "python": "/local/scratch/wang.21020/Muon_reasoning/venv/bin/python"},
    "h200": {"hostname": "ece-drf95318s.coeit.osu.edu", "gpus": [4, 5, 6, 7], "min_free_to_claim": 1,
             "python": "/local/scratch2/wang.21020/Muon_reasoning/venv/bin/python"},
}
HOSTS = {"h100x": {"hostname": '0d0a947e76f6a122f42134e7c9e181b9-taskrole1-0', "gpus": [0,1,2,3], "min_free_to_claim": 1, "python": "/gemini/user/private/RebindEval-assets/envs/rebind-h100x/bin/python"}}

STACK_FILES = ("train_surface.py", "surface_contract.py", "surface_symbols.py", "TRAINER_CODE_SHA256.json",
               "worker_e1.py", "surface_eval_scale_opfix.py", "run_e1.py", "smoke_summary_e1.py",
               "prepare_e1x4_4scale.py", "gate_e1x4_4scale.py", "reuse/optim.py", "reuse/optim_e4c.py",
               "reuse/fantastic_loader.py", "reuse/protocol.py")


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
    ap.add_argument("--size", choices=SIZES, required=True)
    ap.add_argument("--stack", type=Path, required=True, help="the registered E1x4 budget stack (unmodified)")
    ap.add_argument("--data-root", type=Path, required=True, help="rr_surface_v4_E1x4")
    ap.add_argument("--source-manifest", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True, help="probe_S.jsonl of the LR-selection panel (recorded only)")
    ap.add_argument("--decision", type=Path, required=True, help="iGSM E4F_SPECTRAL_LR_DECISION.json of this size")
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--host", choices=sorted(HOSTS), required=True)
    ap.add_argument("--microbatch", type=int, default=0, help="0 = 4 at 1.2b, 16 below")
    args = ap.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    stack = args.stack.resolve()
    data = read(args.data_root / "manifest.json")
    assert data["protocol"] == PROTOCOL, f"spectral arms are registered on {PROTOCOL} only, not {data['protocol']}"
    assert data["status"] == "pass", data["status"]

    decision = read(args.decision)
    assert decision["schema"] == "e4f-spectral-lr-decision", decision.get("schema")
    assert decision["task"] == "igsm" and decision["size"] == args.size and decision["block"] == "k0-o22", \
        (decision.get("task"), decision.get("size"), decision.get("block"))
    assert decision.get("complete") is True, "the decision is not complete; nothing is registered before it is"
    rates, unresolved = {}, []
    for s in ("A", "M"):
        for arm, _power in ARMS:
            d = decision["decision"][f"{s}/{arm}"]
            if d.get("final") is True and d.get("status") == "final" and d.get("best_lr") is not None:
                rates[(s, arm)] = float(d["best_lr"])
            else:
                unresolved.append({"unit": f"{s}/{arm}", "status": d.get("status"), "tested": d.get("tested")})
    assert sorted(u["unit"] for u in unresolved) == sorted(decision.get("unresolved", [])), \
        "the decision's own list of unresolved units disagrees with its entries"
    assert rates, "no spectral arm has a final learning rate at this size"

    sources = read(args.source_manifest)["sources"]
    host = dict(HOSTS[args.host], microbatch=args.microbatch or (4 if args.size == "1.2b" else 16))
    tag = f"rrsurf-e1x4-{args.size}"
    horizon = data["schedules"][f"schedule_k0_s{SEED}"]["steps"]
    assert {k["steps"] for k in data["schedules"].values()} == {horizon}, "schedules disagree on horizon"
    full = [s for s in EVAL_STEPS if s < horizon] + [horizon]
    cells, units = [], []

    def cell(s, arm, power, lr, rotation, unit, steps, eval_steps):
        key = f"schedule_k{rotation}_s{SEED}"
        cid = f"{tag}{'-smoke' if args.phase == 'SMOKE' else ''}-{s}-{arm}-lr{lr_tag(lr)}-k{rotation}-o{SEED % 100}"
        cells.append({"id": cid, "unit": unit, "arm": arm, "source": s, "source_path": sources[s]["path"],
                      "size": args.size, "optimizer": "spectral", "main_lr": lr, "aux_lr": 3e-5,
                      "spectral_power": power, "spectral_anneal_steps": 0,
                      "rotation": rotation, "order_seed": SEED,
                      "schedule": data["files"][key]["path"], "schedule_sha256": data["files"][key]["sha256"],
                      "steps": steps, "schedule_total_steps": horizon, "eval_steps": eval_steps,
                      "worker_eval_steps": list(eval_steps), "matmul_precision": "tf32",
                      "run_dir": str(args.run_root / cid)})
        return cid

    if args.phase == "SMOKE":
        s = next(x for x in ("M", "A") if any((x, arm) in rates for arm, _ in ARMS))
        ids = [cell(s, arm, power, float(f"{rates[(s, arm)] * 0.3:.3g}"), 0, f"{s}-smoke", 4, [2, 4])
               for arm, power in ARMS if (s, arm) in rates]
        units.append({"id": f"{s}-smoke", "cells": ids, "launch_order": 0})
    else:
        for rotation, _seed in BLOCKS:
            for s in ("A", "M"):
                for arm, power in ARMS:
                    if (s, arm) not in rates:
                        continue
                    unit = f"{s}-{arm}-k{rotation}-o{SEED % 100}"
                    cid = cell(s, arm, power, rates[(s, arm)], rotation, unit, horizon, full)
                    units.append({"id": unit, "cells": [cid], "launch_order": len(units)})
    expected = len([1 for s in ("A", "M") for arm, _ in ARMS if (s, arm) in rates]) * len(BLOCKS)
    assert len({c["id"] for c in cells}) == len(cells)
    assert args.phase == "SMOKE" and 1 <= len(cells) <= 2 or args.phase == "E1" and len(cells) == expected, len(cells)

    used = sorted({c["schedule"] for c in cells})
    data_files = [args.data_root / "manifest.json", args.data_root / "eval_plan.json",
                  *(args.data_root / f"probe_{p}.jsonl" for p in ("M", "G1", "G2")),
                  *(args.data_root / u for u in used), Path(data["train"]["path"]), Path(data["dev"]["path"]),
                  args.source_manifest, args.panel, args.panel.parent / "manifest.json", args.decision]
    campaign = {
        "schema": "rr-surface-v5-scale-campaign", "extension": "E1X4_4SCALE", "arms": "spectral",
        "phase": args.phase, "size": args.size, "budget": "e1x4", "status": "frozen_pending_gate",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "root": str(ROOT), "report_root": str(args.report), "eval_root": str(args.report / "evaluations"),
        "run_root": str(args.run_root), "data_root": str(args.data_root),
        "train_path": data["train"]["path"], "dev_path": data["dev"]["path"],
        "source_manifest_path": str(args.source_manifest), "trainer_protocol": "RR-surface-v5-SCALE",
        "evaluator": "surface_eval_scale_opfix.py",
        "probes": {p: {"path": str(args.data_root / f"probe_{p}.jsonl"), "sha256": data["files"][f"probe_{p}"]["sha256"],
                       "rows": data["files"][f"probe_{p}"]["rows"]} for p in ("M", "G1", "G2")},
        "selection_panel": entry(args.panel),
        "spectral_lr_decision": entry(args.decision),
        "lr_table": {f"{s}/{arm}": lr for (s, arm), lr in sorted(rates.items())},
        "unresolved": unresolved,
        "lr_rule": ("DESIGN_E1X4_4SCALE.json learning_rates.spectral: the learning rates selected in E4F for "
                    "spectral_p05 and spectral_p1 at this scale and source, not retuned for the longer budget; "
                    "an unresolved (source, arm) has no rate and no cell (DESIGN_E4F.json spectral_arms.learning_rate)"),
        "hosts": {args.host: host}, "wandb_mode": "offline",
        "wandb_entity": "wenbinwang248-nanyang-technological-university-singapore",
        "wandb_project": "Muon Tail-end Reasoning", "wandb_group": f"{tag}-spectral-{args.phase.lower()}",
        "gate_path": str(args.report / "EXECUTION_GATE.json"), "units": units, "cells": cells,
        "code_files": [entry(stack / n) for n in STACK_FILES] + [entry(Path(__file__).resolve())],
        "data_files": [entry(p) for p in data_files],
    }
    args.report.mkdir(parents=True)
    (args.report / "CAMPAIGN.json").write_text(json.dumps(campaign, indent=2) + "\n")
    print(json.dumps({"campaign": str(args.report / "CAMPAIGN.json"), "sha256": sha(args.report / "CAMPAIGN.json"),
                      "budget": "e1x4", "horizon": horizon, "eval_steps": full,
                      "cells": [(c["id"], c["main_lr"], c["spectral_power"]) for c in cells],
                      "unresolved": [u["unit"] for u in unresolved]}))


if __name__ == "__main__":
    main()
