"""After a role-wise SMOKE campaign: confirm the scale evaluator scored the two role-wise probe units.

smoke_summary_e1.py checks that training, scoring and weight deletion worked. It does not know about the role-wise
panels. The registered analysis (rolewise_primary.py) reads summaries["G2"]["unit"]["<family>/G2_trained_pairs"] and
["<family>/G2_heldout_pairs"] from every cell's final COMPLETE.json; if the scale evaluator dropped or renamed those
units, sixteen cells per scale would train and score to nothing. This reads the smoke's own evaluations and requires
both units, with rows, for every primary family at every scored step. It reads no accuracy.

Writes ROLEWISE_SMOKE_CHECK.json beside the campaign and exits non-zero on failure.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

PANELS = ("G2_trained_pairs", "G2_heldout_pairs")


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
    args = ap.parse_args()
    campaign = read(args.campaign)
    assert campaign["phase"] == "SMOKE" and campaign["extension"] == "ROLEWISE_4SCALE"
    report = Path(campaign["report_root"])
    families = campaign["rolewise"]["primary_families"]
    problems, seen = [], []
    for cell in campaign["cells"]:
        for step in cell["eval_steps"]:
            path = Path(campaign["eval_root"]) / cell["id"] / ("step%04d" % step) / "COMPLETE.json"
            if not path.exists():
                problems.append("missing %s" % path)
                continue
            units = (read(path).get("summaries", {}).get("G2", {}).get("unit")) or {}
            rows = {}
            for family in families:
                for panel in PANELS:
                    key = "%s/%s" % (family, panel)
                    n = (units.get(key) or {}).get("n", 0)
                    rows[key] = n
                    if not n:
                        problems.append("%s step %d: unit %s absent or empty" % (cell["id"], step, key))
            seen.append({"cell": cell["id"], "step": step, "units_in_G2": len(units),
                         "rolewise_units_with_rows": sum(1 for v in rows.values() if v),
                         "rows_per_rolewise_unit": sorted(set(rows.values()))})
    out = {"status": "fail" if problems else "pass", "campaign_sha256": sha(args.campaign),
           "primary_families": families, "panels": list(PANELS), "checked": seen, "problems": problems,
           "note": "presence and row counts only; no accuracy was read"}
    target = report / "ROLEWISE_SMOKE_CHECK.json"
    if target.exists():
        raise FileExistsError("refusing to overwrite %s" % target)
    target.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": out["status"], "problems": problems[:5], "checked": len(seen)}))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
