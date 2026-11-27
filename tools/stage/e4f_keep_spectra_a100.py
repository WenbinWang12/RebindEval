"""E4F on the A100 server: keep the final-step weights of every run and compute the dW spectra.

Written 2026-11-24. The tool that does this on the H100 / H200 servers (e4f_keep_spectra.py) was never installed on
the A100 server, and on that day those servers could not be reached to copy it. This file is b2_keep_spectra.py of
the four-scale experiments (same server, same author, same imported functions) with the E4F campaign discovery,
paths and record fields. spectra() (analysis 2 of ANALYSIS_PLAN_MECH.md) is imported unchanged from
vtp_keep_export_spectra.py, and the record has the same keys as the E4F records written on the other servers
(experiment, task, size, stage, block, cell, ...).

One difference from the original tool: this file does NOT export model folders. The runs of the export block
(k0-o21, stages components and spectral; DESIGN_E4F.json, "weights") keep their hard link after the spectra are
written and get the marker EXPORT_PENDING, so that they can be exported later by the original tool, which works on
the same <run root>/_export_keep/<cell>/ layout. Every other run is released as soon as its spectra exist.

  --mode keep   every 20 s: for every cell of every campaign under reports/RR_E4F_20261121/<task>/<size>/<stage>/<block>/
                whose training is complete (run_manifest.json status "pass"), hard-link the final-step weights file
                into <run root>/_export_keep/<cell>/ (same filesystem as the run), or checkpoint-final.pt if the
                weights file is already gone.
  --mode work   one cell at a time: dW spectra ->
                reports/RR_E4F_20261121_DW_SPECTRA/<task>/<size>/<stage>/<block>/<cell>/ ; then the link is removed
                and DONE is written (export block: the link stays, EXPORT_PENDING is written).
CPU only. Smoke campaigns are ignored. Never writes into run or campaign report directories.
"""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import time

EXPORT_BLOCK = (0, 20261021)
EXPORT_STAGES = ("components", "spectral")
HOST = socket.gethostname().split(".")[0]


def load_vtp(root):
    path = root / "scripts" / "rr_vartrace_passes_stage_tools_20261121" / "vtp_keep_export_spectra.py"
    spec = importlib.util.spec_from_file_location("vtp_tool", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def log(root, mode, text):
    line = f"{time.strftime('%F %T %Z')} [{mode}] {text}"
    print(line, flush=True)
    with (root / "reports" / "RR_E4F_20261121" / f"keep_spectra_{HOST}.log").open("a") as f:
        f.write(line + "\n")


def campaigns(root):
    for camp_path in sorted((root / "reports" / "RR_E4F_20261121").glob("*/*/*/*/CAMPAIGN.json")):
        try:
            campaign = read(camp_path)
        except ValueError:
            continue
        if campaign.get("phase") != "E4F" or "e4f" not in campaign or not Path(campaign["run_root"]).is_dir():
            continue
        yield camp_path, campaign


def paths(root, campaign, cell):
    e = campaign["e4f"]
    tag = Path(e["task"]) / e["size"] / e["stage"] / e["block"]
    keep = Path(campaign["run_root"]) / "_export_keep" / cell["id"]
    return {"tag": str(tag), "keep": keep, "kept_w": keep / f"weights-{cell['steps']:04d}.pt",
            "kept_c": keep / "checkpoint-final.pt", "done": keep / "DONE", "pending": keep / "EXPORT_PENDING",
            "spectra": root / "reports" / "RR_E4F_20261121_DW_SPECTRA" / tag / cell["id"]}


def keep_round(root):
    for _, campaign in campaigns(root):
        for cell in campaign["cells"]:
            p = paths(root, campaign, cell)
            if p["done"].exists() or p["kept_w"].exists() or p["kept_c"].exists():
                continue
            run = Path(cell["run_dir"])
            manifest = run / "run_manifest.json"
            if not manifest.is_file():
                continue
            try:
                m = read(manifest)
            except ValueError:
                continue
            if m.get("status") != "pass" or m.get("steps") != cell["steps"]:
                continue
            p["keep"].mkdir(parents=True, exist_ok=True)
            source_w, source_c = run / p["kept_w"].name, run / "checkpoint-final.pt"
            try:
                if source_w.is_file():
                    os.link(source_w, p["kept_w"])
                    log(root, "keep", f"{p['tag']} {cell['id']}: hard link of {source_w.name}")
                elif source_c.is_file():
                    os.link(source_c, p["kept_c"])
                    log(root, "keep", f"{p['tag']} {cell['id']}: {source_w.name} already deleted; hard link of checkpoint-final.pt")
                else:
                    log(root, "keep", f"MISSED {p['tag']} {cell['id']}: training complete, no weights file left")
                    p["done"].write_text("missed " + time.strftime("%F %T %Z") + "\n")
            except FileNotFoundError:
                continue


def work_round(root, vtp, vtp_path, threads):
    import numpy as np
    import torch
    torch.set_num_threads(threads)
    for camp_path, campaign in campaigns(root):
        e = campaign["e4f"]
        host_class = sorted(campaign["hosts"])[0]
        for cell in campaign["cells"]:
            p = paths(root, campaign, cell)
            if p["done"].exists() or not (p["kept_w"].exists() or p["kept_c"].exists()):
                continue
            have = (p["spectra"] / "DW_SPECTRA.json").is_file()
            if have and p["pending"].exists():
                continue                    # export block: spectra written, link kept for the export
            fails = p["keep"] / "FAILURES"
            if fails.exists() and int(fails.read_text()) >= 3:
                continue
            kind = "weights" if p["kept_w"].exists() else "checkpoint"
            label = f"{p['tag']} {cell['id']}"
            try:
                if not have:
                    state = torch.load(p["kept_w"] if kind == "weights" else p["kept_c"], map_location="cpu", weights_only=False)
                    assert state["step"] == cell["steps"] and state["format"] in ("rr-surface-weights-v1", "rr-fantastic-checkpoint-v2")
                    weights = state["model"]
                    del state
                    t0 = time.time()
                    result, sigma = vtp.spectra(weights, cell["source_path"])
                    del weights
                    p["spectra"].mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(p["spectra"] / "DW_SIGMA.npz", **sigma)
                    skip = ("run_dir", "source_path", "data_root", "train_path", "dev_path", "probes")
                    record = {"experiment": "E4F", **{k: e[k] for k in ("task", "size", "stage", "block")},
                              "cell": {k: v for k, v in cell.items() if k not in skip},
                              "campaign_sha256": vtp.sha(camp_path), "host_class": host_class, "step": cell["steps"],
                              "finetuned_state_from": kind,
                              "pretrained_model_safetensors_sha256": vtp.sha(Path(cell["source_path"]) / "model.safetensors"),
                              "svd": "torch.linalg.svdvals on float64, CPU", "torch": torch.__version__,
                              "tool_sha256": vtp.sha(Path(__file__).resolve()), "spectra_function_file_sha256": vtp.sha(vtp_path),
                              "seconds": round(time.time() - t0, 1),
                              "sigma_file": "DW_SIGMA.npz (float32 singular values, key L<layer>.<type>)",
                              "sigma_file_sha256": vtp.sha(p["spectra"] / "DW_SIGMA.npz"), **result}
                    tmp = p["spectra"] / "DW_SPECTRA.json.tmp"
                    tmp.write_text(json.dumps(record, indent=1) + "\n")
                    os.replace(tmp, p["spectra"] / "DW_SPECTRA.json")
                    mm = result["param_weighted_model_mean"]
                    log(root, "work", f"spectra {label}: 224 matrices, {record['seconds']} s (model mean: stable rank {mm['stable_rank']:.2f}, E_16 {mm['E_16']:.3f}, rel update {mm['rel_update']:.4f})")
            except Exception as exc:
                n = int(fails.read_text()) + 1 if fails.exists() else 1
                fails.write_text(str(n))
                log(root, "work", f"FAILED {label} (attempt {n}): {type(exc).__name__}: {exc}")
                continue
            if (cell["rotation"], cell["order_seed"]) == EXPORT_BLOCK and e["stage"] in EXPORT_STAGES:
                p["pending"].write_text("spectra written " + time.strftime("%F %T %Z") + "; link kept for the model export\n")
                log(root, "work", f"export pending {label}: link kept")
                continue
            for f in (p["kept_w"], p["kept_c"]):
                if f.exists():
                    f.unlink()
            p["done"].write_text("done " + time.strftime("%F %T %Z") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--mode", choices=("keep", "work"), required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    root = a.root.resolve()
    lock = open(f"/tmp/e4f_keep_spectra_{a.mode}.lock", "a")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"an E4F {a.mode} process is already running on this host")
    vtp, vtp_path = (None, None)
    if a.mode == "work":
        os.nice(10)
        vtp, vtp_path = load_vtp(root)
    log(root, a.mode, f"started (pid {os.getpid()}, {Path(__file__).name})")
    while True:
        try:
            keep_round(root) if a.mode == "keep" else work_round(root, vtp, vtp_path, a.threads)
        except Exception as exc:
            log(root, a.mode, f"round error: {type(exc).__name__}: {exc}")
        if a.once:
            break
        time.sleep(20 if a.mode == "keep" else 30)


if __name__ == "__main__":
    main()
