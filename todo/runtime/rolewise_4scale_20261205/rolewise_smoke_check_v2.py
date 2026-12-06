"""Role-wise SMOKE check, version 2 (2026-12-06). Replaces rolewise_smoke_check.py as the queue's check.

Why version 1 could not pass. It required, in the smoke's own evaluations, both role-wise units with rows for every
primary family at every scored step. A smoke cannot show that: worker_e1.py passes --limit-rows 8 to the evaluator in
the SMOKE phase, so each probe is scored on its first 8 rows only, and the first 8 rows of probe_G2.jsonl are one
unit of one family. Version 1 therefore failed at 300M (h200) and 520M (h100) on smokes that had trained, scored and
passed smoke_summary_e1.py. Nothing was wrong with the runs.

What the check is for. rolewise_primary.py reads summaries["G2"]["unit"]["<family>/G2_trained_pairs"] and
["<family>/G2_heldout_pairs"] from every cell's final COMPLETE.json. If the scale evaluator dropped or renamed those
units, sixteen cells per scale would train and score to nothing.

What version 2 establishes, in two parts.
  1. From the smoke: at every scored step of every smoke cell, the units the evaluator reported for G2 are exactly
     the probe_unit values of the rows it scored (the first N rows of the registered G2 probe file, N = the summary's
     own row count), with the same row count per unit. The evaluator groups by the row's probe_unit field and takes
     the key verbatim (surface_eval_scale_opfix.py); this shows it on the rows a smoke scores.
  2. From the registered probe file (sha256 checked against the campaign): every primary family has rows under both
     "<family>/G2_trained_pairs" and "<family>/G2_heldout_pairs". The main phase scores every row (the evaluator
     refuses --limit-rows outside SMOKE), so these are the units a main cell will report.
It reads no accuracy.

Writes ROLEWISE_SMOKE_CHECK.json beside the campaign, in the schema gate_rolewise_4scale.py reads (status,
campaign_sha256), with check_version 2. It refuses to overwrite: a failed version-1 record has to be moved aside
first, by name, and is listed in the output under "supersedes". Exits non-zero on failure.
--out writes elsewhere (for a dry run against real smoke outputs).
"""
import argparse
import collections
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
    ap.add_argument("--out", type=Path, help="write here instead of <report>/ROLEWISE_SMOKE_CHECK.json (dry run)")
    args = ap.parse_args()
    campaign = read(args.campaign)
    assert campaign["phase"] == "SMOKE" and campaign["extension"] == "ROLEWISE_4SCALE"
    report = Path(campaign["report_root"])
    families = campaign["rolewise"]["primary_families"]
    probe = campaign["probes"]["G2"]
    problems, seen = [], []

    # part 2: the registered probe file carries both units for every primary family
    probe_sha = sha(probe["path"])
    if probe_sha != probe["sha256"]:
        problems.append("G2 probe file does not match the campaign: %s" % probe_sha)
    rows = [json.loads(line) for line in Path(probe["path"]).open(encoding="utf-8") if line.strip()]
    if len(rows) != probe["rows"]:
        problems.append("G2 probe file has %d rows, the campaign registered %d" % (len(rows), probe["rows"]))
    in_file = collections.Counter(r["probe_unit"] for r in rows)
    static = {}
    for family in families:
        for panel in PANELS:
            key = "%s/%s" % (family, panel)
            static[key] = in_file.get(key, 0)
            if not static[key]:
                problems.append("probe file: unit %s absent or empty" % key)
    unknown = sorted(u for u in in_file if u.partition("/")[2] not in PANELS)
    if unknown:
        problems.append("probe file: units outside the two role-wise panels: %s" % unknown[:5])

    # part 1: on the rows a smoke scores, the evaluator's units are the rows' probe_unit values
    for cell in campaign["cells"]:
        for step in cell["eval_steps"]:
            path = Path(campaign["eval_root"]) / cell["id"] / ("step%04d" % step) / "COMPLETE.json"
            if not path.exists():
                problems.append("missing %s" % path)
                continue
            g2 = read(path).get("summaries", {}).get("G2", {})
            units = {u: v.get("n", 0) for u, v in (g2.get("unit") or {}).items()}
            n = g2.get("n", 0)
            expected = dict(collections.Counter(r["probe_unit"] for r in rows[:n]))
            if not n or not units:
                problems.append("%s step %d: no G2 rows or units scored" % (cell["id"], step))
            elif units != expected:
                problems.append("%s step %d: evaluator units %s differ from the probe_unit of the %d scored rows %s"
                                % (cell["id"], step, units, n, expected))
            seen.append({"cell": cell["id"], "step": step, "rows_scored": n, "units_reported": units,
                         "units_expected_from_probe_rows": expected})

    superseded = sorted(p.name for p in report.glob("ROLEWISE_SMOKE_CHECK.v1_failed_*.json"))
    out = {"status": "fail" if problems else "pass", "check_version": 2, "campaign_sha256": sha(args.campaign),
           "primary_families": families, "panels": list(PANELS),
           "probe_file": {"path": probe["path"], "sha256": probe_sha, "rows": len(rows),
                          "rows_per_rolewise_unit": sorted(set(static.values())),
                          "rolewise_units_with_rows": sum(1 for v in static.values() if v),
                          "rolewise_units_required": len(static)},
           "checked": seen, "problems": problems, "supersedes": superseded,
           "note": "version 2: the smoke shows the evaluator keys G2 units by the probe_unit of the rows it scored "
                   "(--limit-rows 8 in SMOKE); the registered probe file shows both role-wise units exist for every "
                   "primary family. Presence and row counts only; no accuracy was read. "
                   "AMENDMENT_ROLEWISE_SMOKE_CHECK_V2_20261206.md"}
    target = args.out if args.out else report / "ROLEWISE_SMOKE_CHECK.json"
    if target.exists():
        raise FileExistsError("refusing to overwrite %s" % target)
    target.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": out["status"], "check_version": 2, "problems": problems[:5], "checked": len(seen),
                      "rolewise_units_with_rows": out["probe_file"]["rolewise_units_with_rows"],
                      "rows_per_rolewise_unit": out["probe_file"]["rows_per_rolewise_unit"]}))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
