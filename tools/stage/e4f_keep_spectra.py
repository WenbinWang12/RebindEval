"""E4F: keep the final-step weights of every run, compute the dW spectra, export one block.

User rule of 2026-11-21: before trained weights are deleted, upload one seed per setting and run the analyses that
need weights. Same procedure as vtp_keep_export_spectra.py of the multi-pass experiment, whose functions spectra()
(analysis 2 of ANALYSIS_PLAN_MECH.md) and export_folder() are imported from that file unchanged.

  --mode keep   every 20 s: for every cell of every campaign under reports/RR_E4F_20261121/<task>/<size>/<stage>/<block>/
                whose run root is on this host and whose training is complete, hard-link the final-step weights file
                into <run root>/_export_keep/<cell>/ (same filesystem as the run), or checkpoint-final.pt if the
                weights file is already gone.
  --mode work   one cell at a time: dW spectra for every cell ->
                reports/RR_E4F_20261121_DW_SPECTRA/<task>/<size>/<stage>/<block>/<cell>/ ; for the cells of block
                k0-o21 of the components and spectral stages a model folder -> exports/RR_E4F_20261121/<task>-<size>/
                pretrain-<adamw|muon>_arm-<arm>/ (weights reloaded and compared tensor by tensor); then the link is
                removed and DONE is written.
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
SOURCE_NAME = {"A": "adamw", "M": "muon"}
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
        campaign = read(camp_path)
        if campaign.get("phase") != "E4F" or not Path(campaign["run_root"]).is_dir():
            continue
        yield camp_path, campaign


def paths(root, camp_path, campaign, cell):
    e = campaign["e4f"]
    tag = Path(e["task"]) / e["size"] / e["stage"] / e["block"]
    keep = Path(campaign["run_root"]) / "_export_keep" / cell["id"]
    return {"tag": str(tag), "keep": keep, "kept_w": keep / f"weights-{cell['steps']:04d}.pt",
            "kept_c": keep / "checkpoint-final.pt", "done": keep / "DONE",
            "spectra": root / "reports" / "RR_E4F_20261121_DW_SPECTRA" / tag / cell["id"],
            "export": root / "exports" / "RR_E4F_20261121" / f"{e['task']}-{e['size']}"
                      / f"pretrain-{SOURCE_NAME[cell['source']]}_arm-{cell['arm']}"}


def keep_round(root):
    for camp_path, campaign in campaigns(root):
        for cell in campaign["cells"]:
            p = paths(root, camp_path, campaign, cell)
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


def card(cell, campaign, info):
    e = campaign["e4f"]
    rows = [("experiment", "E4F: component and spectral arms"), ("task", e["task"]), ("model size", e["size"]),
            ("base model", f"`{info['base_repo']}` (revision `{info['base_revision']}`)"),
            ("pretraining optimizer of the base model", SOURCE_NAME[cell["source"]]), ("arm", cell["arm"]),
            ("hidden-matrix optimizer", cell["optimizer"]),
            ("matrices updated by Muon", cell.get("muon_components", "all hidden matrices" if cell["optimizer"] == "muon" else "none")),
            ("share of hidden parameters updated by Muon", cell.get("muon_share", "n/a")),
            ("main learning rate", cell["main_lr"]), ("AdamW learning rate of the remaining hidden matrices", cell.get("adamw_hidden_lr", "n/a")),
            ("spectral power p", cell.get("spectral_power", "n/a")), ("auxiliary AdamW learning rate", cell["aux_lr"]),
            ("training", "682 optimizer steps, global batch 64, 48 warmup steps, cosine decay to 0.1 of the peak, weight decay 0, gradient clipping 1.0"),
            ("schedule rotation / order seed", f"k{cell['rotation']} / {cell['order_seed']}"),
            ("float32 matmul precision", cell["matmul_precision"]), ("host class", info["host_class"]),
            ("weights taken at", f"optimizer step {cell['steps']} (final step)"), ("run id", cell["id"])]
    table = "\n".join(f"| {k} | {v} |" for k, v in rows)
    name = f"pretrain-{SOURCE_NAME[cell['source']]}_arm-{cell['arm']}"
    return ("---\n" f"base_model: {info['base_repo']}\n" "library_name: transformers\ntags:\n- fine-tuned\n---\n\n"
            f"# {name} ({e['task']}, {e['size']})\n\n"
            "Fine-tuned model from experiment E4F (which hidden matrices Muon updates, and the spectral shape of the update).\n\n"
            "| field | value |\n|---|---|\n" + table + "\n\n"
            "`model.safetensors` holds the fine-tuned weights. `config.json` and the tokenizer files are byte-identical\n"
            "copies of the base model's files. `EXPORT.json` records the provenance and SHA256 values.\n")


def work_round(root, vtp, vtp_path, threads):
    import numpy as np
    import torch
    torch.set_num_threads(threads)
    for camp_path, campaign in campaigns(root):
        e = campaign["e4f"]
        host_class = sorted(campaign["hosts"])[0]
        for cell in campaign["cells"]:
            p = paths(root, camp_path, campaign, cell)
            if p["done"].exists() or not (p["kept_w"].exists() or p["kept_c"].exists()):
                continue
            fails = p["keep"] / "FAILURES"
            if fails.exists() and int(fails.read_text()) >= 3:
                continue
            kind = "weights" if p["kept_w"].exists() else "checkpoint"
            state = torch.load(p["kept_w"] if kind == "weights" else p["kept_c"], map_location="cpu", weights_only=False)
            want_export = ((cell["rotation"], cell["order_seed"]) == EXPORT_BLOCK and e["stage"] in EXPORT_STAGES)
            label = f"{p['tag']} {cell['id']}"
            try:
                assert state["step"] == cell["steps"] and state["format"] in ("rr-surface-weights-v1", "rr-fantastic-checkpoint-v2")
                weights = state["model"]
                del state
                if not (p["spectra"] / "DW_SPECTRA.json").is_file():
                    t0 = time.time()
                    result, sigma = vtp.spectra(weights, cell["source_path"])
                    p["spectra"].mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(p["spectra"] / "DW_SIGMA.npz", **sigma)
                    record = {"experiment": "E4F", **{k: e[k] for k in ("task", "size", "stage", "block")},
                              "cell": {k: v for k, v in cell.items() if k not in ("run_dir", "source_path")},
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
                    log(root, "work", f"spectra {label}: {record['seconds']} s (stable rank {mm['stable_rank']:.2f}, E_16 {mm['E_16']:.3f}, rel update {mm['rel_update']:.4f})")
                if want_export and not (p["export"] / "EXPORT.json").is_file():
                    t0 = time.time()
                    p["export"].parent.mkdir(parents=True, exist_ok=True)
                    result = vtp.export_folder(weights, cell["source_path"], p["export"])
                    manifest = read(campaign["source_manifest_path"])["sources"][cell["source"]]
                    revision = Path(cell["source_path"]) / "REVISION"
                    info = {"base_repo": manifest.get("repo") or Path(cell["source_path"]).name,
                            "base_revision": revision.read_text().strip() if revision.is_file() else "unknown",
                            "host_class": host_class, "step": cell["steps"]}
                    (p["export"] / "README.md").write_text(card(cell, campaign, info), encoding="utf-8")
                    export = {"status": "exported", "experiment": "E4F", "task": e["task"], "model_size": e["size"],
                              "size": f"{e['task']}-{e['size']}", "stage": e["stage"], "block": e["block"], "arm": cell["arm"],
                              "cell": cell, "campaign": str(camp_path), "campaign_sha256": vtp.sha(camp_path),
                              "spectra_record": str(p["spectra"] / "DW_SPECTRA.json"), "kept_file": kind,
                              "exported_unix": time.time(), "seconds": round(time.time() - t0, 1),
                              "tool_sha256": vtp.sha(Path(__file__).resolve()), **info, **result}
                    (p["export"] / "EXPORT.json").write_text(json.dumps(export, indent=2) + "\n")
                    log(root, "work", f"exported {label} -> {p['export'].relative_to(root)} ({result['model_safetensors_bytes'] / 1e9:.2f} GB, tensors equal after reload)")
            except Exception as exc:
                n = int(fails.read_text()) + 1 if fails.exists() else 1
                fails.write_text(str(n))
                log(root, "work", f"FAILED {label} (attempt {n}): {type(exc).__name__}: {exc}")
                continue
            for f in (p["kept_w"], p["kept_c"]):
                if f.exists():
                    f.unlink()
            p["done"].write_text("done " + time.strftime("%F %T %Z") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--mode", choices=("keep", "work"), required=True)
    ap.add_argument("--threads", type=int, default=4)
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
    log(root, a.mode, f"started (pid {os.getpid()})")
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
