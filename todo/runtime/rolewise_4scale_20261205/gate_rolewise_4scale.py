"""Write the execution gate for one frozen role-wise 4-scale campaign (SMOKE or E1).

Evidence: every registered code and data file matches its hash; the role-wise data manifest passes and carries its
two audit findings; the E1 stop-equivalence checks pass. For the main phase the campaign's host class must have a
passing smoke of *this* trainer on *this* data at *this* size, together with a passing role-wise smoke check (the two
role-wise probe units were scored for every primary family).

Unlike gate_e1x4_4scale.py, the size is read from the smoke's own CAMPAIGN.json, because SMOKE_SUMMARY.json carries
no size and a summary of another size must not stand in.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

ROOT = Path("/research/nfs_liu_1736/wang.21020/Muon_reasoning")
E1S = ROOT / "reports/RR_SURFACE_V4_E1S_20261021"


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--smoke-root", type=Path, required=True,
                    help="directory whose smoke*/ subdirectories hold the smokes of this size")
    args = ap.parse_args()
    campaign = read(args.campaign)
    assert campaign["extension"] == "ROLEWISE_4SCALE"
    if Path(campaign["gate_path"]).exists():
        raise FileExistsError("refusing to overwrite %s" % campaign["gate_path"])
    for e in campaign["code_files"] + campaign["data_files"]:
        assert sha(e["path"]) == e["sha256"], e["path"]
    manifest_path = Path(campaign["data_root"]) / "manifest.json"
    manifest = read(manifest_path)
    assert manifest["protocol"] == "RR-rolewise-v1" and manifest["status"] == "pass"
    assert manifest["no_training_row_contains_a_held_out_pair"] is True
    assert manifest["all_probe_gold_official_verified"] is True
    assert manifest["rolewise_name_plan_sha256"] == campaign["rolewise"]["name_plan_sha256"]
    equivalence = sorted(E1S.glob("STOP_EQUIV_*.json"))
    assert equivalence and all(read(p)["status"] == "pass" for p in equivalence)
    evidence = [manifest_path, *equivalence]
    smoke_hosts = []
    if campaign["phase"] != "SMOKE":
        trainer = sha(Path(__file__).parent / "train_surface.py")
        contract = sha(Path(__file__).parent / "surface_contract.py")
        for summary in sorted(args.smoke_root.glob("smoke*/SMOKE_SUMMARY.json")):
            smoke_campaign_path = summary.parent / "CAMPAIGN.json"
            check_path = summary.parent / "ROLEWISE_SMOKE_CHECK.json"
            if not check_path.exists():
                continue
            s, sc, check = read(summary), read(smoke_campaign_path), read(check_path)
            registered_contract = [e["sha256"] for e in sc["code_files"] if e["path"].endswith("/surface_contract.py")]
            if (s["status"] == "pass" and s["trainer_sha256"] == trainer and registered_contract == [contract]
                    and s["campaign_sha256"] == sha(smoke_campaign_path) == check["campaign_sha256"]
                    and sc["size"] == campaign["size"] and sc["data_root"] == campaign["data_root"]
                    and check["status"] == "pass"):
                smoke_hosts.append(s["host_class"])
                evidence += [summary, check_path, smoke_campaign_path]
        assert set(campaign["hosts"]) <= set(smoke_hosts), \
            "no passing role-wise smoke of this trainer at %s on %s (found %s)" % (
                campaign["size"], sorted(campaign["hosts"]), sorted(set(smoke_hosts)))
    gate = {"status": "pass", "campaign_sha256": sha(args.campaign), "phase": campaign["phase"], "time": time.time(),
            "smoke_passed_host_classes": sorted(set(smoke_hosts)),
            "evidence": [{"path": str(p), "sha256": sha(p)} for p in evidence]}
    Path(campaign["gate_path"]).write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: gate[k] for k in ("status", "phase", "smoke_passed_host_classes")}))


if __name__ == "__main__":
    main()
