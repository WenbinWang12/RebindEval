"""Register (freeze) the A-source rerun extension: seeds 20261021 and 20261023 at the E1-setting LRs.

User decision 2026-10-23, after the seed-20261022 rerun put the A-source held-out-name gap at the most frequent
level near zero (final -2.0 [-14.3, +18.4], AUC +0.1 [-2.9, +2.7]; two rotations). Together with that rerun the
A source has 6 (seed, rotation) blocks at the E1-setting LRs. Queued ahead of the remaining A-source E4c arms
(rotation k2); H200 GPUs 4-7 and H100 GPUs 0-3 only.

Original rerun description:

Preregistered rule (proposal section 2): a case whose E1-setting optimum differs from the E1 LR is rerun
at the new LR on seed 20261022, rotations k0/k2, with all ten evaluation points. Only the A source moved
(A/AdamW 1e-4 -> 3e-4, A/Muon 1e-3 -> 3e-3). Units = (source, rotation) pairs of AdamW and Muon (one host
type per pair), claimed as soon as one GPU is idle (H200 4-7, H100 0-3). Same data, schedules, probes and
evaluation as E1; trainer = the E4c trainer, whose AdamW / Muon paths are identical to E1 (CPU-tested).
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

from prepare_e4c_campaign import HOSTS, ROOT, CODE, V3, V4S, LR2, E1, EVAL_STEPS, sha, read, entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--lr-selection", type=Path, required=True, help="E1-setting LR decision")
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--sources", default="A")
    ap.add_argument("--seeds", default="20261021,20261023")
    args = ap.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    data = read(args.data_root / "manifest.json")
    decision = read(args.lr_selection)["decision"]
    seeds = [int(x) for x in args.seeds.split(",")]
    horizon = data["schedules"][f"schedule_k0_s{seeds[0]}"]["steps"]
    sources_manifest = ROOT / "reports/RR_SURFACE_V1_20261020/EXPECTED_SOURCES_MANIFEST.json"
    source_paths = {k: v["path"] for k, v in read(sources_manifest)["sources"].items()}
    units, cells = [], []
    for seed, rotation in ((sd, r) for sd in seeds for r in (0, 2)):
        for s in args.sources.split(","):
            unit = f"{s}-k{rotation}-o{seed % 100}"
            key = f"schedule_k{rotation}_s{seed}"
            ids = []
            for o in ("adamw", "muon"):
                lr = decision[f"{s}/{o}"]["selected_lr"]
                cid = f"rrsurf-v4e1rr-{s}-{o}-lr{lr:g}-k{rotation}-o{seed % 100}"
                ids.append(cid)
                cells.append({"id": cid, "unit": unit, "arm": o, "source": s, "source_path": source_paths[s], "optimizer": o,
                              "main_lr": lr, "aux_lr": 3e-5, "rotation": rotation, "order_seed": seed,
                              "schedule": data["files"][key]["path"], "schedule_sha256": data["files"][key]["sha256"],
                              "steps": horizon, "schedule_total_steps": horizon, "eval_steps": EVAL_STEPS + [horizon],
                              "run_dir": str(args.run_root / cid)})
            units.append({"id": unit, "cells": ids, "launch_order": len(units)})
    code = [CODE / n for n in ("train_surface.py", "surface_contract.py", "surface_symbols.py", "TRAINER_CODE_SHA256.json",
                               "worker_e1.py", "surface_eval_e1.py", "run_e1.py", "prepare_e4c_campaign.py",
                               "prepare_rerun_campaign.py", "prepare_rerun2_campaign.py", "reuse/optim.py", "reuse/optim_e4c.py",
                               "reuse/fantastic_loader.py", "reuse/protocol.py")]
    code += [V4S / "compile_e1.py", V3 / "surface_compile_v3.py", V3 / "surface_symbols.py"]
    code += [Path(e["path"]) for e in read(LR2 / "CAMPAIGN.json")["code_files"] if "/rr_surface_v3_20261021/" not in e["path"]]
    used = sorted({c["schedule"] for c in cells})
    data_files = [args.data_root / "manifest.json", args.data_root / "eval_plan.json",
                  *(args.data_root / f"probe_{p}.jsonl" for p in ("M", "G1", "G2")), *(args.data_root / u for u in used),
                  Path(data["train"]["path"]), Path(data["dev"]["path"]), sources_manifest, args.lr_selection, E1]
    campaign = {
        "schema": "rr-surface-v4-e1-lr-rerun-campaign", "phase": "E1RERUN2", "status": "frozen_pending_gate",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "root": str(ROOT), "report_root": str(args.report), "eval_root": str(args.report / "evaluations"),
        "run_root": str(args.run_root), "data_root": str(args.data_root),
        "train_path": data["train"]["path"], "dev_path": data["dev"]["path"], "source_manifest_path": str(sources_manifest),
        "trainer_protocol": "RR-surface-v4-E4C",
        "probes": {p: {"path": str(args.data_root / f"probe_{p}.jsonl"), "sha256": data["files"][f"probe_{p}"]["sha256"],
                       "rows": data["files"][f"probe_{p}"]["rows"]} for p in ("M", "G1", "G2")},
        "lr_selection": entry(args.lr_selection), "e1_reference_campaign": entry(E1), "hosts": HOSTS,
        "wandb_entity": "wenbinwang248-nanyang-technological-university-singapore",
        "wandb_project": "Muon Tail-end Reasoning", "wandb_group": "rr-surface-v4-e1-rerun2",
        "gate_path": str(args.report / "EXECUTION_GATE.json"), "units": units, "cells": cells,
        "code_files": [entry(p) for p in code], "data_files": [entry(p) for p in data_files],
    }
    args.report.mkdir(parents=True)
    (args.report / "CAMPAIGN.json").write_text(json.dumps(campaign, indent=2) + "\n")
    print(json.dumps({"campaign": str(args.report / "CAMPAIGN.json"), "sha256": sha(args.report / "CAMPAIGN.json"),
                      "cells": [(c["id"], c["main_lr"]) for c in cells]}))


if __name__ == "__main__":
    main()
