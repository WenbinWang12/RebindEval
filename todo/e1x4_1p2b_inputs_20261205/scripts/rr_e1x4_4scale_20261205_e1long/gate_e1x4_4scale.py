"""Write the execution gate for one frozen E1X4 4-scale campaign (SMOKE or E1).

Evidence: every registered code/data file matches its hash; the data audit of the campaign's own registration passes
for this exact manifest; that registration's contract CPU tests end OK; the E1 stop-equivalence checks pass. For the
main phase the campaign's host class must have a passing smoke of *this* trainer (byte-identical train_surface.py)
under the 4-scale report root -- the 130M E1long/E1x4 smokes are of a different trainer and do not count.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

ROOT = Path("/research/nfs_liu_1736/wang.21020/Muon_reasoning")
E1S = ROOT / "reports/RR_SURFACE_V4_E1S_20261021"
AUDIT = {
    "RR-surface-v4-E1long": (ROOT / "reports/RR_SURFACE_V4_E1LONG_20261023", "E1LONG_CPU_TEST_LOG.txt"),
    "RR-surface-v4-E1x4": (ROOT / "reports/RR_SURFACE_V4_E1X4_20261027", "E1X4_CPU_TEST_LOG.txt"),
}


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
    ap.add_argument("--smoke-root", type=Path, required=True,
                    help="directory whose smoke*/SMOKE_SUMMARY.json files cover this trainer (the 4-scale report root)")
    args = ap.parse_args()
    campaign = read(args.campaign)
    for e in campaign["code_files"] + campaign["data_files"]:
        assert sha(e["path"]) == e["sha256"], e["path"]
    protocol = read(Path(campaign["data_root"]) / "manifest.json")["protocol"]
    audit_root, cpu_log = AUDIT[protocol]
    audit = read(audit_root / "DATA_AUDIT.json")
    assert audit["status"] == "pass" and audit["manifest_sha256"] == sha(Path(campaign["data_root"]) / "manifest.json")
    assert (audit_root / cpu_log).read_text().rstrip().endswith("OK"), cpu_log
    equivalence = sorted(E1S.glob("STOP_EQUIV_*.json"))
    assert equivalence and all(read(p)["status"] == "pass" for p in equivalence)
    evidence = [audit_root / "DATA_AUDIT.json", audit_root / cpu_log, *equivalence]
    smoke_hosts = []
    if campaign["phase"] != "SMOKE":
        trainer = sha(Path(__file__).parent / "train_surface.py")
        for summary in sorted(args.smoke_root.glob("smoke*/SMOKE_SUMMARY.json")):
            s = read(summary)
            if s["status"] == "pass" and s["trainer_sha256"] == trainer and s.get("size", campaign["size"]) == campaign["size"]:
                smoke_hosts.append(s["host_class"])
                evidence.append(summary)
        assert set(campaign["hosts"]) <= set(smoke_hosts), \
            f"no passing smoke of this trainer/size on {sorted(campaign['hosts'])} (found {sorted(set(smoke_hosts))})"
    gate = {"status": "pass", "campaign_sha256": sha(args.campaign), "phase": campaign["phase"], "time": time.time(),
            "smoke_passed_host_classes": sorted(set(smoke_hosts)),
            "evidence": [{"path": str(p), "sha256": sha(p)} for p in evidence]}
    Path(campaign["gate_path"]).write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps({k: gate[k] for k in ("status", "phase", "smoke_passed_host_classes")}))


if __name__ == "__main__":
    main()
