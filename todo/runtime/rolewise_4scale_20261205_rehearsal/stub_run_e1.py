"""REHEARSAL STUB standing in for run_e1.py + worker_e1.py + the evaluator. Trains nothing, touches no GPU.

Same command line and the same gate checks as the real driver; for every cell it re-verifies the registered files
and the gate evidence the way worker_e1.py does, then fabricates the files a finished cell leaves behind.
  STUB_FAIL_CELL=<cell id>   that cell fails (run directory with a checkpoint left behind, STATUS failed)
  STUB_DROP_UNIT=1           the evaluations lack the held-out role-wise unit
  STUB_CELL_SECONDS=<float>  pause after each cell
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, d):
    Path(p).write_text(json.dumps(d, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--campaign-sha256", required=True)
    ap.add_argument("--host-class", required=True)
    args = ap.parse_args()
    if sha(args.campaign) != args.campaign_sha256:
        raise ValueError("campaign differs from the reviewed registration")
    campaign = read(args.campaign)
    host = campaign["hosts"][args.host_class]
    gate = read(campaign["gate_path"])
    if gate["status"] != "pass" or gate["campaign_sha256"] != args.campaign_sha256:
        raise ValueError("execution gate missing or for a different campaign")
    if campaign["phase"] != "SMOKE" and args.host_class not in gate["smoke_passed_host_classes"]:
        raise ValueError("this host class has no passing smoke for the frozen trainer")
    report = Path(campaign["report_root"])
    (report / "claims").mkdir(exist_ok=True)
    state_path = report / ("RUN_STATE_%s.json" % args.host_class)
    state = read(state_path) if state_path.exists() else {"campaign_sha256": args.campaign_sha256, "jobs": []}
    state.update(status="running", pid=os.getpid(), started=time.time())
    write(state_path, state)
    cells = {c["id"]: c for c in campaign["cells"]}
    families = list(campaign["rolewise"]["primary_families"]) + ["Fother0", "Fother1"]
    for unit in sorted(campaign["units"], key=lambda u: u["launch_order"]):
        claim = report / "claims" / (unit["id"] + ".json")
        if not claim.exists():
            write(claim, {"unit": unit["id"], "host_class": args.host_class})
        for cid in unit["cells"]:
            cell = cells[cid]
            worker = report / "workers" / cid
            if (worker / "STATUS.json").exists() and read(worker / "STATUS.json")["status"] == "complete":
                continue
            worker.mkdir(parents=True, exist_ok=True)
            for e in campaign["code_files"] + campaign["data_files"] + gate["evidence"]:   # as worker_e1.py does
                if sha(e["path"]) != e["sha256"]:
                    raise ValueError("Frozen input or gate evidence changed: %s" % e["path"])
            run = Path(cell["run_dir"])
            run.mkdir(parents=True)   # like the real worker: an existing run directory is an error
            steps = cell["steps"]
            first = run / ("checkpoint-%04d.pt" % steps)
            first.write_bytes(os.urandom(4096))
            os.link(first, run / "checkpoint-last.pt")
            os.link(first, run / "checkpoint-final.pt")
            write(run / "run_manifest.json", {"status": "pass", "steps": steps})
            write(run / "metrics.json", [{"step": steps, "loss": 1.0}])
            write(run / "ACTUAL_CONSUMPTION.json", {"committed_events": steps * 64})
            write(run / "recipe.json", {"main_lr": cell["main_lr"]})
            write(run / "weights_index.json", {"steps": cell["eval_steps"]})
            if cid == os.environ.get("STUB_FAIL_CELL"):
                write(worker / "STATUS.json", {"status": "failed", "host_class": args.host_class})
                state["status"] = "failed"
                write(state_path, state)
                raise SystemExit("a cell failed; driver stopped (rehearsal)")
            for step in cell["eval_steps"]:
                out = Path(campaign["eval_root"]) / cid / ("step%04d" % step)
                out.mkdir(parents=True)
                units = {}
                for i, fam in enumerate(families):
                    up = 0.25 if cell["optimizer"] == "muon" else 0.0
                    units[fam + "/G2_trained_pairs"] = {"n": 8, "official": 0.5 + up * (i % 2)}
                    if not os.environ.get("STUB_DROP_UNIT"):
                        units[fam + "/G2_heldout_pairs"] = {"n": 8, "official": 0.25}
                    units[fam + "/G2_other"] = {"n": 8, "official": 0.5}
                for name in ("M", "G1", "G2"):
                    write(out / (name + "_BATCH_CHECK.json"), {"status": "pass"})
                write(out / "COMPLETE.json", {"status": "pass", "weights_deleted_after_scoring": True,
                                              "elapsed_seconds": 1.0, "gpu_peak_allocated_gb": 1.0,
                                              "summaries": {"M": {}, "G1": {}, "G2": {"unit": units}}})
            write(worker / "STATUS.json", {"status": "complete", "host_class": args.host_class, "host": "rehearsal",
                                           "gpu": host["gpus"][0], "microbatch": host["microbatch"], "stages": []})
            time.sleep(float(os.environ.get("STUB_CELL_SECONDS", "0.5")))
    state.update(status="complete", finished=time.time())
    write(state_path, state)


if __name__ == "__main__":
    main()
