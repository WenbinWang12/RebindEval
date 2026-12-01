"""Rescore the final step of a packaged VarTrace E4F block with vt_rescore.

The package carries per-item outputs but not the reference items or the scoring code; both live on
the server. The probe files are checked against the sha256 recorded in the packaged CAMPAIGN.json
before a single item is scored.

Usage: python3 rescore_pkg_vt.py <package e4f_components dir> <project root> <size>
Output: {"cells": {"<size>/<block>/<source>/<arm>": {...}}, "scoring_conflicts": N}
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

PKG = Path(sys.argv[1])
PROJ = Path(sys.argv[2])
SIZE = sys.argv[3]
DATA_ROOT = PROJ / "data" / "rr_vartrace_v1_E1"

sys.path.insert(0, str(PROJ / "scripts/rr_vartrace_v1_20261024"))
sys.path.insert(0, str(PROJ / "scripts/rr_vartrace_rescore_20261025"))
import vt_task                                                             # noqa: E402
import vt_generate                                                         # noqa: E402
import vt_rescore                                                          # noqa: E402

FAMS = vt_rescore.family_maps(vt_task, vt_generate)
_items = {}


def items(probes):
    key = str(DATA_ROOT)
    if key not in _items:
        d = {}
        for pr in probes:
            f = DATA_ROOT / ("probe_%s.jsonl" % pr)
            if f.exists():
                with open(f, encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            r = json.loads(line)
                            d[r["id"]] = r
        _items[key] = d
    return _items[key]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


out, conflicts = {}, 0
base = PKG / "reports" / "RR_E4F_20261121" / "vartrace" / SIZE / "components"
for camp in sorted(base.glob("*")):
    cp = camp / "CAMPAIGN.json"
    if not cp.is_file():
        continue
    C = json.load(open(cp))
    block = camp.name
    probes = [p for p in ("M", "G1", "G2", "CF", "S") if p in (C.get("probes") or {})]
    for pr in probes:
        want = C["probes"][pr].get("sha256")
        got = sha256(DATA_ROOT / ("probe_%s.jsonl" % pr)) if (DATA_ROOT / ("probe_%s.jsonl" % pr)).exists() else None
        if want and got != want:
            sys.exit("probe %s sha256 %s != recorded %s; refusing to score" % (pr, got, want))
    for cell in C["cells"]:
        cid, budget = cell["id"], cell["steps"]
        d = camp / "evaluations" / cid / ("step%04d" % budget)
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
                    it = items(probes)[g["id"]]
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
            out[f"{SIZE}/{block}/{cell['source']}/{cell['arm']}"] = rec
print(json.dumps({"cells": out, "scoring_conflicts": conflicts}))
