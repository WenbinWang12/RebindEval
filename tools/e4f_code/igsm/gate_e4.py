"""Write the execution gate for one frozen E4c campaign (SMOKE or E4) after its evidence passes."""
import argparse
import hashlib
import json
from pathlib import Path
import time

ROOT = Path("/home/wenbin/Muon_reasoning")
E1S = ROOT / "reports/RR_SURFACE_V4_E1S_20261021"
BASE = ROOT / "reports/RR_SURFACE_V4_E4C_20261022"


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
    for e in campaign["code_files"] + campaign["data_files"]:
        assert sha(e["path"]) == e["sha256"], e["path"]
    audit = read(E1S / "DATA_AUDIT.json")
    assert audit["status"] == "pass" and audit["manifest_sha256"] == sha(Path(campaign["data_root"]) / "manifest.json")
    assert (BASE / "E4_CPU_TEST_LOG.txt").read_text().rstrip().endswith("OK")
    equivalence = sorted(E1S.glob("STOP_EQUIV_*.json"))
    assert equivalence and all(read(p)["status"] == "pass" for p in equivalence)
    evidence = [E1S / "DATA_AUDIT.json", BASE / "E4_CPU_TEST_LOG.txt", *equivalence]
    smoke_hosts = []
    if campaign["phase"] != "SMOKE":
        trainer = sha(Path(__file__).parent / "train_surface.py")
        for summary in sorted(BASE.glob("smoke*/SMOKE_SUMMARY.json")):
            s = read(summary)
            if s["status"] == "pass" and s["trainer_sha256"] == trainer:
                smoke_hosts.append(s["host_class"])
                evidence.append(summary)
        assert smoke_hosts, "no passing smoke for the E4c trainer"
    gate = {"status": "pass", "campaign_sha256": sha(args.campaign), "phase": campaign["phase"], "time": time.time(),
            "smoke_passed_host_classes": sorted(set(smoke_hosts)),
            "evidence": [{"path": str(p), "sha256": sha(p)} for p in evidence]}
    Path(campaign["gate_path"]).write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps({k: gate[k] for k in ("status", "phase", "smoke_passed_host_classes")}))


if __name__ == "__main__":
    main()
