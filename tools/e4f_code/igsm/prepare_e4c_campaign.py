"""Register (freeze) E4c: spectrum-interpolated Muon and the two-phase Muon -> AdamW schedule (or its smoke).

Arms (hidden matrices; auxiliary AdamW 3e-5 unchanged), all at the source's selected Muon LR:
  spectral_p0      exact-SVD Muon (bridge to the NS5 Muon of E1)
  spectral_p05     spectrum (sigma/sigma_max)^0.5, Frobenius-matched to Muon
  spectral_p1      normalised momentum direction (gradient-descent spectrum), Frobenius-matched
  spectral_anneal  p rising linearly 0 -> 1 over the run
  switch220        NS5 Muon to step 220, then AdamW at the source's selected AdamW LR (20-step ramp)
Each cell is its own unit (claimed by any host with one idle GPU; host recorded as a covariate, the E1
references are themselves cross-host); rotations k0 then k2, seed 20261022, E1s data and
probes; reference = the matching E1 full-AdamW and NS5-Muon cells. Hosts: idle H200 GPUs 4-7 and
H100 GPUs 0-3, claimed as soon as one is idle (user, 2026-10-22). Smoke: arms p05 and switch, 4 steps, switch at step 2.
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
E1 = ROOT / "reports/RR_SURFACE_V4_E1S_20261021/e1/CAMPAIGN.json"
EVAL_STEPS = [20, 30, 45, 70, 100, 150, 220, 320, 460]
SWITCH = 220
HOSTS = {"h100": {"hostname": "ece-cnc197130s.coeit.osu.edu", "gpus": [0, 1, 2, 3], "microbatch": 32,
                  "min_free_to_claim": 1, "python": "/local/scratch/wang.21020/Muon_reasoning/venv/bin/python"},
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("SMOKE", "E4C"), required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--lr-selection", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--smoke-tag", default="")
    ap.add_argument("--h200-gpus", default="4,5,6,7", help="comma list; 0,1 only with the user's consent")
    args = ap.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    hosts = json.loads(json.dumps(HOSTS))
    hosts["h200"]["gpus"] = [int(g) for g in args.h200_gpus.split(",")]
    data = read(args.data_root / "manifest.json")
    decision = read(args.lr_selection)["decision"]
    smoke = args.phase == "SMOKE"
    sources = ("M",) if smoke else ("A", "M")
    rotations = (0,) if smoke else (0, 2)
    seed = 20261022
    horizon = data["schedules"][f"schedule_k0_s{seed}"]["steps"]
    steps = 4 if smoke else horizon
    eval_steps = [2, 4] if smoke else EVAL_STEPS + [horizon]
    switch = 2 if smoke else SWITCH
    lrs = {(s, o): decision[f"{s}/{o}"]["selected_lr"] for s in sources for o in ("adamw", "muon")}
    arms = (("spectral_p0", "spectral", {"spectral_power": 0.0, "spectral_anneal_steps": 0}),
            ("spectral_p05", "spectral", {"spectral_power": 0.5, "spectral_anneal_steps": 0}),
            ("spectral_p1", "spectral", {"spectral_power": 1.0, "spectral_anneal_steps": 0}),
            ("spectral_anneal", "spectral", {"spectral_power": 0.0, "spectral_anneal_steps": horizon}),
            ("switch220", "switch", {"switch_step": switch}))
    sources_manifest = ROOT / "reports/RR_SURFACE_V1_20261020/EXPECTED_SOURCES_MANIFEST.json"
    source_paths = {k: v["path"] for k, v in read(sources_manifest)["sources"].items()}
    e1 = read(E1)
    units, cells = [], []
    if smoke:
        arms = tuple(a for a in arms if a[0] in ("spectral_p05", "switch220"))
    for order, (rotation, s) in enumerate((r, s) for r in rotations for s in sources):
        key = f"schedule_k{rotation}_s{seed}"
        reference = sorted(c["id"] for c in e1["cells"] if (c["source"], c["rotation"], c["order_seed"]) == (s, rotation, seed))
        for arm, optimizer, extra in arms:
            unit = f"{s}-{arm}-k{rotation}-o{seed % 100}"
            cid = f"rrsurf-v4e4c-{('smoke' + args.smoke_tag + '-') if smoke else ''}{s}-{arm}-k{rotation}-o{seed % 100}"
            cell = {"id": cid, "unit": unit, "arm": arm, "source": s, "source_path": source_paths[s],
                    "optimizer": optimizer, "main_lr": lrs[s, "muon"], "aux_lr": 3e-5, "rotation": rotation,
                    "order_seed": seed, "schedule": data["files"][key]["path"], "schedule_sha256": data["files"][key]["sha256"],
                    "steps": steps, "schedule_total_steps": horizon, "eval_steps": eval_steps,
                    "run_dir": str(args.run_root / cid), "e1_reference_cells": reference, **extra}
            if optimizer == "spectral":
                cell.setdefault("switch_step", 0)
            if optimizer == "switch":
                cell.update(switch_adamw_lr=lrs[s, "adamw"], spectral_power=0.0, spectral_anneal_steps=0)
            cells.append(cell)
            units.append({"id": unit, "cells": [cid], "launch_order": len(units)})
    code = [CODE / n for n in ("train_surface.py", "surface_contract.py", "surface_symbols.py", "TRAINER_CODE_SHA256.json",
                               "worker_e1.py", "surface_eval_e1.py", "run_e1.py", "prepare_e4c_campaign.py",
                               "reuse/optim.py", "reuse/optim_e4c.py", "reuse/fantastic_loader.py", "reuse/protocol.py")]
    code += [V4S / "compile_e1.py", V3 / "surface_compile_v3.py", V3 / "surface_symbols.py"]
    code += [Path(e["path"]) for e in read(LR2 / "CAMPAIGN.json")["code_files"] if "/rr_surface_v3_20261021/" not in e["path"]]
    used = sorted({c["schedule"] for c in cells})
    data_files = [args.data_root / "manifest.json", args.data_root / "eval_plan.json",
                  *(args.data_root / f"probe_{p}.jsonl" for p in ("M", "G1", "G2")), *(args.data_root / u for u in used),
                  Path(data["train"]["path"]), Path(data["dev"]["path"]), sources_manifest, args.lr_selection, E1]
    campaign = {
        "schema": "rr-surface-v4-e4c-campaign", "phase": args.phase, "status": "frozen_pending_gate",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "root": str(ROOT), "report_root": str(args.report), "eval_root": str(args.report / "evaluations"),
        "run_root": str(args.run_root), "data_root": str(args.data_root),
        "train_path": data["train"]["path"], "dev_path": data["dev"]["path"], "source_manifest_path": str(sources_manifest),
        "trainer_protocol": "RR-surface-v4-E4C",
        "probes": {p: {"path": str(args.data_root / f"probe_{p}.jsonl"), "sha256": data["files"][f"probe_{p}"]["sha256"],
                       "rows": data["files"][f"probe_{p}"]["rows"]} for p in ("M", "G1", "G2")},
        "lr_selection": {**entry(args.lr_selection), "lrs": {f"{s}/{o}": v for (s, o), v in lrs.items()}},
        "e1_reference_campaign": entry(E1), "hosts": hosts,
        "wandb_entity": "wenbinwang248-nanyang-technological-university-singapore",
        "wandb_project": "Muon Tail-end Reasoning", "wandb_group": f"rr-surface-v4-e4c-{args.phase.lower()}",
        "gate_path": str(args.report / "EXECUTION_GATE.json"), "units": units, "cells": cells,
        "code_files": [entry(p) for p in code], "data_files": [entry(p) for p in data_files],
    }
    args.report.mkdir(parents=True)
    (args.report / "CAMPAIGN.json").write_text(json.dumps(campaign, indent=2) + "\n")
    print(json.dumps({"campaign": str(args.report / "CAMPAIGN.json"), "sha256": sha(args.report / "CAMPAIGN.json"),
                      "units": len(units), "cells": len(cells), "h200_gpus": hosts["h200"]["gpus"]}))


if __name__ == "__main__":
    main()
