"""Read-only snapshot. Run on BOTH OSU hosts; run directories can be node-local."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import socket
import subprocess


def audit(root):
    e4f = root / "reports/RR_E4F_20261121"
    if not e4f.is_dir():
        raise FileNotFoundError(e4f)
    result = {"observed_utc": datetime.now(timezone.utc).isoformat(), "hostname": socket.gethostname(),
              "queue_released": False, "source_mutations": False, "blocks": {},
              "failed_markers": [p.name for p in sorted(e4f.glob("*.FAILED"))]}
    for task, block in (("igsm", "k0-o22"), ("igsm", "k2-o22"),
                        ("vartrace", "k0-o22"), ("vartrace", "k2-o22")):
        base = e4f / task / "1.2b/components" / block
        cp = base / "CAMPAIGN.json"
        campaign = json.loads(cp.read_text())
        info = {"campaign_sha256": hashlib.sha256(cp.read_bytes()).hexdigest(),
                "hosts": sorted(campaign["hosts"]), "cells": len(campaign["cells"]),
                "claims": [p.name for p in sorted((base / "claims").glob("*.json"))],
                "workers": [], "run_directories_on_this_node": [], "final_complete": 0}
        for cell in campaign["cells"]:
            status = base / "workers" / cell["id"] / "STATUS.json"
            if status.exists():
                st = json.loads(status.read_text())
                info["workers"].append({"cell": cell["id"], **{k: st.get(k) for k in
                    ("status", "attempt", "stage", "returncode", "host_class", "hostname")}})
            if Path(cell["run_dir"]).exists():
                info["run_directories_on_this_node"].append(cell["id"])
            final = Path(campaign["eval_root"]) / cell["id"] / ("step%04d" % max(cell["eval_steps"])) / "COMPLETE.json"
            info["final_complete"] += int(final.exists())
        info["completed_status"] = sum(w["status"] == "complete" for w in info["workers"])
        result["blocks"][task + "/" + block] = info
    result["chain_log_tails"] = {}
    for name in ("h200_1p2b_vartrace", "h200_1p2b_igsm"):
        p = e4f / ("chain_" + name + ".log")
        result["chain_log_tails"][name] = p.read_text().splitlines()[-8:] if p.exists() else []
    output = subprocess.check_output(["ps", "-u", str(__import__("os").getuid()), "-o", "pid=,ppid=,args="], text=True)
    # Only experiment launch commands, never environment variables or unrelated processes.
    result["processes"] = [line.strip() for line in output.splitlines()
                           if any(s in line for s in ("e4f_chain.sh", "e4f_wait_then_chain.sh", "run_e1.py", "worker_e1.py"))
                           and "audit_osu_queue" not in line]
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = audit(args.root)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"receipt": str(args.out), "hostname": result["hostname"],
                      "blocks": {k: {"complete": v["completed_status"], "workers": len(v["workers"]),
                                    "claims": len(v["claims"]), "run_dirs": len(v["run_directories_on_this_node"])}
                                 for k, v in result["blocks"].items()},
                      "failed_markers": result["failed_markers"]}, indent=2))
