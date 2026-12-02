"""VarTrace spectral grid and p0: valid-derivation Rebind at the FINAL step only.

The package's E4F_UNITS_final.csv and E4F_CELL_PROBE_LEVEL.csv accumulate every evaluation step into one row
(the step is not part of their key), so they cannot be read as final-step numbers. Table tab:vtcomp of the paper
needs the final step alone, scored "valid" by vt_rescore.score and pooled over tiers.

This reads the step-682 per-item outputs of every complete VarTrace E4F cell and reports, per cell and probe,
the valid / exact / answer accuracy pooled over all items, plus per level.

Uses stage/block/cell IDs to retain every distinct LR trial.

Usage: python -I vt_spectral_final_rescore_20261202.py <project root> <size> > out.json
"""
import collections
import json
import os
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
SIZE = sys.argv[2]
E4F = "RR_E4F_20261121"

sys.path.insert(0, str(ROOT / "scripts/rr_vartrace_v1_20261024"))
sys.path.insert(0, str(ROOT / "scripts/rr_vartrace_rescore_20261025"))
import vt_task                                                             # noqa: E402
import vt_generate                                                         # noqa: E402
import vt_rescore                                                          # noqa: E402

FAMS = vt_rescore.family_maps(vt_task, vt_generate)
_items = {}


def items(data_root, probes):
    key = str(data_root)
    if key not in _items:
        d = {}
        for pr in probes:
            f = Path(data_root) / ("probe_%s.jsonl" % pr)
            if f.exists():
                with open(f, encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            r = json.loads(line)
                            d[r["id"]] = r
        _items[key] = d
    return _items[key]


out, conflicts = {}, 0
base = ROOT / "reports" / E4F / "vartrace" / SIZE
for camp in sorted(base.glob("spectral*/*")):
    cp = camp / "CAMPAIGN.json"
    if not cp.is_file():
        continue
    C = json.load(open(cp))
    block = camp.name
    probes = [p for p in ("M", "G1", "G2", "CF", "S") if p in (C.get("probes") or {})]
    for cell in C["cells"]:
        cid, budget = cell["id"], cell["steps"]
        d = Path(C["eval_root"]) / cid / ("step%04d" % budget)
        if not (d / "COMPLETE.json").is_file():
            continue
        rec = {}
        for probe in ("M", "G1", "G2"):
            f = d / (probe + ".jsonl")
            if not f.exists():
                continue
            per = collections.defaultdict(lambda: [0, 0, 0, 0])          # n, exact, valid, answer
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    g = json.loads(line)
                    it = items(C["data_root"], probes)[g["id"]]
                    cat, _ = vt_rescore.score(it, g["generated_text"], FAMS[it["family_id"]])
                    if g["solution_correct"] and cat != "valid":
                        conflicts += 1
                    if g["answer_correct"] != (cat in ("valid", "answer_only")):
                        conflicts += 1
                    for L in (g["level"], "ALL"):
                        x = per[L]
                        x[0] += 1
                        x[1] += int(bool(g["solution_correct"]))
                        x[2] += int(cat == "valid")
                        x[3] += int(bool(g["answer_correct"]))
            for L, x in per.items():
                rec[f"{probe}/L{L}"] = {"n": x[0], "exact": 100.0 * x[1] / x[0],
                                        "valid": 100.0 * x[2] / x[0], "answer": 100.0 * x[3] / x[0]}
        if rec:
            rec["step"] = budget
            out[f"{SIZE}/{camp.parent.name}/{block}/{cid}"] = rec
print(json.dumps({"cells": out, "scoring_conflicts": conflicts}))
