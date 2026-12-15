"""Summarize a finished SMOKE campaign (one host class) into SMOKE_SUMMARY.json (any panel count >= 3)."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    args = ap.parse_args()
    campaign = read(args.campaign)
    assert campaign["phase"] == "SMOKE"
    report = Path(campaign["report_root"])
    results, ok = [], True
    host_classes = set()
    for cell in campaign["cells"]:
        status = read(report / "workers" / cell["id"] / "STATUS.json")
        host_classes.add(status["host_class"])
        run = Path(cell["run_dir"])
        manifest = read(run / "run_manifest.json")
        steps = []
        for step in cell["eval_steps"]:
            out = Path(campaign["eval_root"]) / cell["id"] / f"step{step:04d}"
            complete = read(out / "COMPLETE.json")
            checks = [read(p)["status"] for p in out.glob("*_BATCH_CHECK.json")]
            steps.append({"step": step, "complete": complete["status"] == "pass",
                          "weights_deleted": complete.get("weights_deleted_after_scoring") is True
                          and not (run / f"weights-{step:04d}.pt").exists(),
                          "batch_checks": checks, "eval_seconds": complete["elapsed_seconds"],
                          "peak_gb": complete["gpu_peak_allocated_gb"]})
        cell_ok = (status["status"] == "complete" and manifest["status"] == "pass"
                   and (run / f"checkpoint-{cell['steps']:04d}.pt").exists()
                   and all(s["complete"] and s["weights_deleted"] for s in steps)
                   and any(len(s["batch_checks"]) >= 3 and set(s["batch_checks"]) == {"pass"} for s in steps))
        ok &= cell_ok
        results.append({"cell": cell["id"], "ok": cell_ok, "host": status["host"], "gpu": status["gpu"],
                        "microbatch": status["microbatch"], "stages": status["stages"], "steps": steps,
                        "train_metrics_tail": read(run / "metrics.json")[-1]})
    assert len(host_classes) == 1
    trainer = Path(__file__).parent / "train_surface.py"
    summary = {"status": "pass" if ok else "fail", "host_class": host_classes.pop(),
               "campaign_sha256": sha(args.campaign), "trainer_sha256": sha(trainer), "cells": results}
    (report / "SMOKE_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("status", "host_class")}))


if __name__ == "__main__":
    main()
