"""Write the execution gate for one frozen VarTrace-v2 campaign after its evidence passes: frozen code/data SHAs, the
independent data audit of every data directory its cells use, the source manifest re-verified on disk, and (MAIN) a
passing smoke of this exact trainer on every host class of the campaign."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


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
    ap.add_argument("--smoke-root", type=Path, required=True)
    args = ap.parse_args()
    campaign = read(args.campaign)
    for e in campaign["code_files"] + campaign["data_files"]:
        assert sha(e["path"]) == e["sha256"], e["path"]
    evidence = []
    for data in sorted({Path(c["data_root"]) for c in campaign["cells"]}):
        audit = read(data / "DATA_AUDIT.json")
        assert audit["status"] == "pass" and audit["manifest_sha256"] == sha(data / "manifest.json"), data
        evidence.append(data / "DATA_AUDIT.json")
    sys.path.insert(0, str(Path(__file__).parent))
    from reuse.fantastic_loader import snapshot_file_manifest
    for label, src in read(campaign["source_manifest_path"])["sources"].items():
        if any(c["source_path"] == src["path"] for c in campaign["cells"]):
            assert snapshot_file_manifest(src["path"]) == src["file_manifest"], label
    evidence.append(Path(campaign["source_manifest_path"]))
    smoke_hosts = []
    if campaign["phase"] != "SMOKE":
        trainer = sha(Path(__file__).parent / "train_surface.py")
        for summary in sorted(args.smoke_root.glob("smoke*/SMOKE_SUMMARY.json")):
            s = read(summary)
            if s["status"] == "pass" and s["trainer_sha256"] == trainer:
                smoke_hosts.append(s["host_class"])
                evidence.append(summary)
        assert set(campaign["hosts"]) <= set(smoke_hosts), "no passing smoke of this trainer on the campaign host"
    gate = {"status": "pass", "campaign_sha256": sha(args.campaign), "phase": campaign["phase"], "time": time.time(),
            "smoke_passed_host_classes": sorted(set(smoke_hosts)),
            "evidence": [{"path": str(p), "sha256": sha(p)} for p in evidence]}
    Path(campaign["gate_path"]).write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps({k: gate[k] for k in ("status", "phase", "smoke_passed_host_classes")}))


if __name__ == "__main__":
    main()
