"""E1X4 at 300M / 520M / 1.2B: the 130M analysis (e1x4_analyze.py, sha256 b80a7387...) applied one scale at a time.

Read-only. Derived from scripts/rr_surface_v4_e1x4_20261027/e1x4_analyze.py; the estimator is unchanged:
official full-solution accuracy from analyze_e1.py curves (G2 units = (family, report map), M/G1 units =
families), most frequent level, family-cluster bootstrap with rotations pooled, 2000 draws, seed 20261022,
stability |G2(2728) - G2(2000)| <= 5 pp, and the same three readings of Muon - AdamW at 2,728.

What differs from the 130M script, and why:
  * the arm of a 4x cell is read from the `optimizer` column. The 130M script parsed it out of the cell
    id (`rrsurf-v4e1x4-...`), and the scale cells are named `rrsurf-e1x4-<scale>-...`;
  * 1x is one curves file holding the eight cells DESIGN_E1X4_4SCALE.json names for that scale (k0-o22:
    the selected learning-rate grid cell; k2-o22: the E1 cell), instead of the two 130M files;
  * every result key is prefixed with the scale, as the design's `outputs` block asks;
  * the spectral arms are not read: they are not registered at these scales yet.
The order of the bootstrap calls within a scale is the 130M order, and each scale starts its own
generator at the registered seed.

    python -I e1x4_4scale_analyze.py --scale 300m --x4 <curves_long.csv> --x2 <curves_long.csv> \
        --x1 <selected one-pass curves_long.csv> [--scale 520m --x4 ... --x2 ... --x1 ...] --out <dir>
"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path

import numpy as np

B = 2000
SEED = 20261022


def auc(points):
    points = sorted(points)
    x = [math.log(s) for s, _ in points]
    y = [a for _, a in points]
    return sum((x[i + 1] - x[i]) * (y[i] + y[i + 1]) / 2 for i in range(len(x) - 1)) / (x[-1] - x[0])


def load(path):
    """{(arm, source, rotation, probe, unit): {step: acc}}, {key: (level, family)}"""
    out, meta = collections.defaultdict(dict), {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["seed"]) != SEED or r["rotation"] not in ("0", "2"):
                continue
            arm = r["optimizer"]
            if arm not in ("adamw", "muon"):
                continue
            k = (arm, r["source"], r["rotation"], r["probe"], r["unit"])
            out[k][int(r["step"])] = float(r["acc"])
            meta[k] = (int(r["level"]), r["family"])
    return out, meta


def boot(pairs, rng):
    fams = sorted({f for f, _ in pairs})
    by = collections.defaultdict(list)
    for f, d in pairs:
        by[f].append(d)
    est = float(np.mean([d for _, d in pairs]))
    draws = [np.mean([d for i in rng.choice(len(fams), len(fams)) for d in by[fams[i]]]) for _ in range(B)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"estimate": 100 * est, "ci95": [100 * float(lo), 100 * float(hi)], "n_units": len(pairs),
            "n_families": len(fams)}


def fmt(b):
    return "-" if b is None else f"{b['estimate']:+.1f} [{b['ci95'][0]:+.1f}, {b['ci95'][1]:+.1f}]"


def one_scale(scale, x4_path, x2_path, x1_path, res, lines):
    rng = np.random.default_rng(SEED)
    x4, meta = load(x4_path)
    x2, _ = load(x2_path)
    x1, _ = load(x1_path)
    arms = [a for a in ("adamw", "muon")
            if any(k[0] == a for k in x4) and all(2728 in v for k, v in x4.items() if k[0] == a)]
    pending = sorted({k[0] for k in x4} - set(arms))
    res["arms_analysed"][scale] = arms
    res["arms_pending"][scale] = pending
    cells = {name: len({(k[0], k[1], k[2]) for k in data}) for name, data in (("x1", x1), ("x2", x2), ("x4", x4))}
    res["cells_read"][scale] = cells
    lines += [f"# {scale}", "", f"Cells read: 1x {cells['x1']}, 2x {cells['x2']}, 4x {cells['x4']} "
              f"(8 expected in each). Arms analysed (all cells at step 2728): {arms}; pending: {pending}", ""]
    units = collections.defaultdict(list)          # (source, probe, level) -> [(rotation, unit)]
    for (arm, src, rot, probe, unit), (level, fam) in meta.items():
        if arm == "adamw":
            units[src, probe, level].append((rot, unit))

    def mean_at(data, arm, src, probe, level, step):
        vals = [data[(arm, src, r, probe, u)][step] for r, u in units[src, probe, level]
                if (arm, src, r, probe, u) in data and step in data[(arm, src, r, probe, u)]]
        return 100 * float(np.mean(vals)) if vals else None

    lines += ["## Most frequent level: mean accuracy by budget (1x = 682-step cells, 2x = E1-long, 4x = E1x4 at "
              "682 / 1364 / 2000 / 2728)", "", "| source | probe | arm | 1x | 2x | 4x@682 | 4x@1364 | 4x@2000 | 4x@2728 |",
              "|---|---|---|---|---|---|---|---|---|"]
    f0 = lambda v: "-" if v is None else f"{v:.1f}"
    for src in ("A", "M"):
        for probe in ("M", "G1", "G2"):
            for arm in arms:
                row = [mean_at(x1, arm, src, probe, 0, 682), mean_at(x2, arm, src, probe, 0, 1364)] + \
                      [mean_at(x4, arm, src, probe, 0, s) for s in (682, 1364, 2000, 2728)]
                res["levels"][f"{scale}/{src}/{probe}/L0/{arm}"] = row
                lines.append(f"| {src} | {probe} | {arm} | " + " | ".join(f0(v) for v in row) + " |")
    lines += ["", "## Stability (G2, most frequent level): G2(2728) - G2(2000), pp; stable if |.| <= 5", "",
              "| source | arm | change | stable |", "|---|---|---|---|"]
    for src in ("A", "M"):
        for arm in arms:
            d = mean_at(x4, arm, src, "G2", 0, 2728) - mean_at(x4, arm, src, "G2", 0, 2000)
            res["stability"][f"{scale}/{src}/{arm}"] = {"change": d, "stable": abs(d) <= 5}
            lines.append(f"| {src} | {arm} | {d:+.1f} | {'yes' if abs(d) <= 5 else 'no'} |")

    def diff(data, a, b, src, probe, level, step):
        pairs = []
        for r, u in units[src, probe, level]:
            ka, kb = (a, src, r, probe, u), (b, src, r, probe, u)
            if ka in data and kb in data and step in data[ka] and step in data[kb]:
                pairs.append((meta[(("adamw",) + ka[1:])][1], data[ka][step] - data[kb][step]))
        return boot(pairs, rng) if pairs else None

    lines += ["", "## Primary: Muon - AdamW on G2, most frequent level (pp, family-cluster 95% CI)", "",
              "| source | 1x (682) | 2x (1364) | 4x (2728) | reading |", "|---|---|---|---|---|"]
    for src in ("A", "M"):
        d1, d2, d4 = (diff(x1, "muon", "adamw", src, "G2", 0, 682), diff(x2, "muon", "adamw", src, "G2", 0, 1364),
                      diff(x4, "muon", "adamw", src, "G2", 0, 2728))
        moving = not (res["stability"][f"{scale}/{src}/adamw"]["stable"] and res["stability"][f"{scale}/{src}/muon"]["stable"])
        if d4["ci95"][1] < 0:
            read = "gap persists at 4x"
        elif d4["ci95"][0] <= 0 <= d4["ci95"][1] and abs(d4["estimate"]) <= 5:
            read = "closed (within 5 pp; not an equivalence claim)"
        else:
            read = "inconclusive"
        read += "; still moving" if moving else ""
        res["primary"][f"{scale}/{src}/muon-adamw"] = {"x1": d1, "x2": d2, "x4": d4, "reading": read}
        lines.append(f"| {src} | {fmt(d1)} | {fmt(d2)} | {fmt(d4)} | {read} |")
    lines += ["", "## Secondary: Muon - AdamW at 2728 by level and probe (pp, family-cluster 95% CI)", "",
              "| source | probe | L0 | L1 | L2 | L3 |", "|---|---|---|---|---|---|"]
    for src in ("A", "M"):
        for probe in ("M", "G1", "G2"):
            by_level = [diff(x4, "muon", "adamw", src, probe, lv, 2728) for lv in range(4)]
            res["primary"][f"{scale}/{src}/{probe}/by_level"] = by_level
            lines.append(f"| {src} | {probe} | " + " | ".join(fmt(c) for c in by_level) + " |")
    lines += ["", "## Secondary: log-step AUC of G2 at the most frequent level, 4x runs (%)", "",
              "| source | arm | AUC |", "|---|---|---|"]
    for src in ("A", "M"):
        for arm in arms:
            vals = [auc(list(x4[(arm, src, r, "G2", u)].items())) for r, u in units[src, "G2", 0]
                    if (arm, src, r, "G2", u) in x4]
            res["auc"][f"{scale}/{src}/{arm}"] = 100 * float(np.mean(vals))
            lines.append(f"| {src} | {arm} | {100 * np.mean(vals):.1f} |")
    lines.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", action="append", required=True)
    ap.add_argument("--x4", type=Path, action="append", required=True)
    ap.add_argument("--x2", type=Path, action="append", required=True)
    ap.add_argument("--x1", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not (len(args.scale) == len(args.x4) == len(args.x2) == len(args.x1)):
        raise SystemExit("give --scale, --x4, --x2 and --x1 once per scale, in the same order")
    res = {"arms_analysed": {}, "arms_pending": {}, "cells_read": {}, "levels": {}, "primary": {}, "stability": {},
           "auc": {}}
    lines = ["# E1X4 at scale: results (official full-solution accuracy, %)", ""]
    for scale, x4, x2, x1 in zip(args.scale, args.x4, args.x2, args.x1):
        one_scale(scale, x4, x2, x1, res, lines)
    args.out.mkdir(parents=True, exist_ok=True)
    # bytes, so that the files are the same whichever platform runs this
    (args.out / "E1X4_4SCALE_RESULTS.json").write_bytes((json.dumps(res, indent=1) + "\n").encode("utf-8"))
    (args.out / "E1X4_4SCALE_RESULTS.md").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
