"""VarTrace E4F cells: per-step curves with valid-derivation scoring, for the matched-loss reading of tab:vtspec.

Why this exists (2026-12-06). The matched-loss reading of the spectral arms needs, per cell and evaluation step,
the gold NLL on Train (M) and the Rebind (G2) accuracy under VALID-DERIVATION scoring. A step's COMPLETE.json
carries the official (exact) check and no valid-derivation figure, so the earlier exporters
(export_vt300_spectral_curves.py, export_vt520_spectral_curves.py), which read COMPLETE.json and fell back to
"official" when no "valid" field was present, wrote exact-match accuracy under a column named G2_valid. This
script re-scores the per-item outputs of every step with vt_rescore.score, exactly as vt_final_rescore.py does
for the final step, and writes both scorings side by side so they cannot be confused again.

It reads only; it writes nothing under the project root. No GPU. One process, one thread.

Usage: python -I vt_curves_rescore.py <project root> <size> [--stages spectral,spectral_lr,spectral_lr_x1,components]
                                      [--arms none,all,spectral_p0,spectral_p05,spectral_p1] > curves.csv
  <size>   300m | 520m | 1.2b (the directory name under reports/RR_E4F_20261121/vartrace/)
  --arms   arms to keep; component campaigns hold 18 arms and only `none` and `all` are needed as references

Columns:
  size, stage, block, cell, source, arm, main_lr, step,
  M_nll            mean gold NLL over the families of M (from COMPLETE.json, as the earlier exporters)
  M_n, M_exact, M_valid, G1_n, G1_exact, G1_valid, G2_n, G2_exact, G2_valid, G2_answer
                   percent, pooled over all items of the probe (all tiers)
stderr: cells and steps read, steps without per-item files, and the number of scoring conflicts
(an item the official check accepts and vt_rescore does not call valid, or an answer flag that disagrees).
A non-zero conflict count means the numbers must not be used.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root", type=Path)
ap.add_argument("size")
ap.add_argument("--stages", default="spectral,spectral_lr,spectral_lr_x1,components")
ap.add_argument("--arms", default="none,all,spectral_p0,spectral_p05,spectral_p1")
args = ap.parse_args()
ROOT, SIZE = args.root, args.size
STAGES, ARMS = args.stages.split(","), set(args.arms.split(","))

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


w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow(["size", "stage", "block", "cell", "source", "arm", "main_lr", "step", "M_nll",
            "M_n", "M_exact", "M_valid", "G1_n", "G1_exact", "G1_valid", "G2_n", "G2_exact", "G2_valid", "G2_answer"])
cells = steps = no_items = conflicts = 0
for stage in STAGES:
    base = ROOT / "reports" / "RR_E4F_20261121" / "vartrace" / SIZE / stage
    for camp in sorted(base.glob("*")):
        cp = camp / "CAMPAIGN.json"
        if not cp.is_file():
            continue
        C = json.load(open(cp))
        probes = [p for p in ("M", "G1", "G2", "CF", "S") if p in (C.get("probes") or {})]
        for cell in C["cells"]:
            if cell["arm"] not in ARMS:
                continue
            got = 0
            for d in sorted((Path(C["eval_root"]) / cell["id"]).glob("step*")):
                done = d / "COMPLETE.json"
                if not done.is_file():
                    continue
                fam = (json.load(open(done)).get("summaries") or {}).get("M", {}).get("family") or {}
                nll = sum(v["gold_nll"] for v in fam.values()) / len(fam) if fam else float("nan")
                acc = {}
                for probe in ("M", "G1", "G2"):
                    f = d / (probe + ".jsonl")
                    if not f.exists():
                        break
                    n = ex = va = an = 0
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
                            n += 1
                            ex += int(bool(g["solution_correct"]))
                            va += int(cat == "valid")
                            an += int(bool(g["answer_correct"]))
                    acc[probe] = (n, 100.0 * ex / n, 100.0 * va / n, 100.0 * an / n)
                if len(acc) != 3:
                    no_items += 1
                    continue
                w.writerow([SIZE, stage, camp.name, cell["id"], cell["source"], cell["arm"], cell.get("main_lr", ""),
                            int(d.name[4:]), "%.10g" % nll,
                            acc["M"][0], "%.6f" % acc["M"][1], "%.6f" % acc["M"][2],
                            acc["G1"][0], "%.6f" % acc["G1"][1], "%.6f" % acc["G1"][2],
                            acc["G2"][0], "%.6f" % acc["G2"][1], "%.6f" % acc["G2"][2], "%.6f" % acc["G2"][3]])
                steps += 1
                got += 1
            cells += bool(got)
print(json.dumps({"size": SIZE, "cells": cells, "steps": steps, "steps_without_item_files": no_items,
                  "scoring_conflicts": conflicts}), file=sys.stderr)
