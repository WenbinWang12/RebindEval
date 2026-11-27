"""iGSM RR-surface E1 analysis at a model size of the scale study (read-only).

Cells: the selected LR-grid points (k0-o22 block; from the LR and LR-extension campaigns) and every E1-phase cell; a
block is (rotation, order seed). Input: curves_long.csv of analyze_e1.py over those campaigns. Units are families (M,
G1) or (family, report map) (G2) within a frequency level. Per (source, probe, level): the final accuracy (step 682) and,
when every evaluation step is present for both optimizers, the AUC (mean accuracy over log step); mean +- SD across
blocks for each optimizer and the paired Muon - AdamW difference with a 95% two-way cluster bootstrap (families x
blocks, 2000 draws, empty draws skipped), as in vt_analyze.py.
"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path

import numpy as np


def auc(pts):
    pts = sorted(pts)
    x = [math.log(s) for s, _ in pts]
    y = [a for _, a in pts]
    return sum((x[i + 1] - x[i]) * (y[i] + y[i + 1]) / 2 for i in range(len(x) - 1)) / (x[-1] - x[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, action="append", required=True, help="LR, LR-extension and E1 campaigns")
    ap.add_argument("--curves", type=Path, required=True)
    ap.add_argument("--decision", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    best = {v["best_cell"] for v in json.loads(a.decision.read_text())["decision"].values()}
    use, steps_of = {}, {}
    for p in a.campaign:
        camp = json.loads(p.read_text())
        for c in camp["cells"]:
            if camp["phase"] == "E1" or c["id"] in best:
                use[c["id"]] = (c["source"], c["optimizer"], f"k{c['rotation']}-o{c['order_seed'] % 100}")
                steps_of[c["id"]] = c["eval_steps"]
    acc = collections.defaultdict(dict)            # (src, opt, probe, level, block, unit, family) -> step -> acc
    for r in csv.DictReader(open(a.curves)):
        if r["cell"] not in use:
            continue
        s, o, b = use[r["cell"]]
        acc[s, o, r["probe"], int(r["level"]), b, r["unit"], r["family"]][int(r["step"])] = 100 * float(r["acc"])
    full = {k: v for k, v in acc.items()}
    final_step = max(max(s) for s in steps_of.values())
    rec = {}
    for key, by in full.items():
        if final_step not in by:
            continue
        rec[key] = {"final": by[final_step]}
        if len(by) == len(next(iter(steps_of.values()))):
            rec[key]["auc"] = 100 * auc([(s, v / 100) for s, v in by.items()])
    rng = np.random.default_rng(20261025)
    groups = collections.defaultdict(list)
    for (s, o, p, lv, b, u, f) in rec:
        if o == "adamw" and (s, "muon", p, lv, b, u, f) in rec:
            groups[s, p, lv].append((b, u, f))
    out, lines = {}, ["| source | probe | level | metric | AdamW mean+-SD | Muon mean+-SD | Muon-AdamW [95% CI] | blocks |",
                      "|---|---|---|---|---|---|---|---|"]
    for (s, p, lv), members in sorted(groups.items()):
        blocks = sorted({b for b, _, _ in members})
        fams = sorted({f for _, _, f in members})
        for metric in ("final", "auc"):
            if not all(metric in rec[s, o, p, lv, b, u, f] for b, u, f in members for o in ("adamw", "muon")):
                continue
            per_block = {o: [np.mean([rec[s, o, p, lv, b, u, f][metric] for bb, u, f in members if bb == b]) for b in blocks]
                         for o in ("adamw", "muon")}
            cell = collections.defaultdict(list)
            for b, u, f in members:
                cell[f, b].append(rec[s, "muon", p, lv, b, u, f][metric] - rec[s, "adamw", p, lv, b, u, f][metric])
            diff = float(np.mean([d for v in cell.values() for d in v]))
            draws = []
            for _ in range(2000):
                fi, bi = rng.choice(len(fams), len(fams)), rng.choice(len(blocks), len(blocks))
                vals = [d for x in fi for y in bi for d in cell.get((fams[x], blocks[y]), [])]
                if vals:
                    draws.append(np.mean(vals))
            lo, hi = np.percentile(draws, [2.5, 97.5])
            item = {o: [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0] for o, v in per_block.items()}
            item.update(diff=diff, ci95=[float(lo), float(hi)], blocks=blocks, units=len(members))
            out[f"{s}/{p}/L{lv}/{metric}"] = item
            lines.append(f"| {s} | {p} | L{lv} | {metric} | {item['adamw'][0]:.1f}+-{item['adamw'][1]:.1f} | "
                         f"{item['muon'][0]:.1f}+-{item['muon'][1]:.1f} | {diff:+.1f} [{lo:+.1f}, {hi:+.1f}] | {len(blocks)} |")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "SCALE_E1_RESULTS.json").write_text(json.dumps(out, indent=1) + "\n")
    (a.out / "SCALE_E1_RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
