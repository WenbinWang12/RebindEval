"""Role-wise main campaign: do the evaluations carry every role-wise unit? (2026-12-06)

The version-2 smoke check cannot see the held-out unit scored, because a smoke scores 8 rows per probe. This reads
the evaluations a main campaign has written so far and compares, for each, the units the evaluator reported for G2
with the probe_unit values of the registered G2 probe file: same unit names, same row count per unit. It reads unit
names and row counts only, no accuracy, and can be run while the campaign is in flight.

Prints one JSON line. With --out it also writes the full record (refuses to overwrite). Exits 1 if any evaluation
written so far differs from the probe file, 2 if none has been written yet.
AMENDMENT_ROLEWISE_SMOKE_CHECK_V2_20261206.md
"""
import argparse
import collections
import hashlib
import json
import sys
import time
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
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    campaign = read(args.campaign)
    assert campaign["phase"] == "E1" and campaign["extension"] == "ROLEWISE_4SCALE"
    probe = campaign["probes"]["G2"]
    assert sha(probe["path"]) == probe["sha256"], "G2 probe file does not match the campaign"
    rows = [json.loads(line) for line in Path(probe["path"]).open(encoding="utf-8") if line.strip()]
    expected = dict(collections.Counter(r["probe_unit"] for r in rows))
    required = ["%s/%s" % (f, p) for f in campaign["rolewise"]["primary_families"] for p in PANELS]
    assert all(expected.get(u) for u in required), "probe file lacks a role-wise unit of a primary family"
    seen, problems = [], []
    for cell in campaign["cells"]:
        for step in cell["eval_steps"]:
            path = Path(campaign["eval_root"]) / cell["id"] / ("step%04d" % step) / "COMPLETE.json"
            if not path.exists():
                continue
            g2 = read(path).get("summaries", {}).get("G2", {})
            units = {u: v.get("n", 0) for u, v in (g2.get("unit") or {}).items()}
            ok = units == expected
            seen.append({"cell": cell["id"], "step": step, "rows_scored": g2.get("n", 0), "units": len(units),
                         "matches_probe_file": ok})
            if not ok:
                missing = sorted(set(expected) - set(units))
                problems.append("%s step %d: %d units reported, %d expected; missing %s" % (
                    cell["id"], step, len(units), len(expected), missing[:4]))
    out = {"status": "none_yet" if not seen else ("fail" if problems else "pass"),
           "time": time.strftime("%F %T %Z"), "campaign_sha256": sha(args.campaign), "size": campaign["size"],
           "units_in_probe_file": len(expected), "rows_per_unit": sorted(set(expected.values())),
           "primary_rolewise_units_required": len(required), "evaluations_checked": len(seen),
           "cells_with_an_evaluation": len({s["cell"] for s in seen}), "problems": problems, "checked": seen,
           "note": "unit names and row counts only; no accuracy was read"}
    if args.out:
        if args.out.exists():
            raise FileExistsError("refusing to overwrite %s" % args.out)
        args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("status", "size", "units_in_probe_file", "rows_per_unit",
                                          "evaluations_checked", "cells_with_an_evaluation")}
                     | {"problems": problems[:3]}))
    return 2 if not seen else (1 if problems else 0)


if __name__ == "__main__":
    sys.exit(main())
