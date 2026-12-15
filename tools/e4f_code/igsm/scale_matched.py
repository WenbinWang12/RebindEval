"""G2 accuracy at matched fit, AdamW vs Muon, over E1 blocks (read-only).

Cells: E1-phase cells of the given campaigns plus, with --decision, the selected LR-grid points; a block is (rotation,
order seed); only blocks where both optimizers have every evaluation step are used. Rule of make_figs_e4c.py, applied
within each block: most frequent level, x = unit-mean M gold NLL per step, y = unit-mean G2 accuracy per step (%),
value = y linearly interpolated in log x at the first step where x crosses the target. Reported per source and target:
each block's AdamW and Muon values, the mean over blocks, and the mean Muon - AdamW difference with a 95% two-way
bootstrap (blocks resampled with replacement, then families within each drawn block; draws where an arm misses the
target in a drawn block are skipped and counted).
"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, action="append", required=True)
    ap.add_argument("--curves", type=Path, action="append", required=True)
    ap.add_argument("--decision", type=Path)
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    best = set()
    if a.decision:
        best = {v["best_cell"] for v in json.loads(a.decision.read_text())["decision"].values()}
    use, nsteps = {}, {}
    for p in a.campaign:
        camp = json.loads(p.read_text())
        for c in camp["cells"]:
            if camp["phase"] == "E1" or c["id"] in best:
                use[c["id"]] = (c["source"], c["optimizer"], f"k{c['rotation']}-o{c['order_seed'] % 100}")
                nsteps[c["id"]] = len(c["eval_steps"])
    raw = collections.defaultdict(dict)        # (src, opt, block, probe, family, unit) -> step -> (acc, nll)
    for path in a.curves:
        for r in csv.DictReader(open(path)):
            if r["cell"] in use and int(r["level"]) == a.level and r["probe"] in ("M", "G2"):
                s, o, b = use[r["cell"]]
                raw[s, o, b, r["probe"], r["family"], r["unit"]][int(r["step"])] = (100 * float(r["acc"]), float(r["nll"]))
    need = max(nsteps.values())
    data = collections.defaultdict(list)       # (src, opt, block, probe) -> [(family, steps, acc[], nll[])]
    for (s, o, b, p, f, u), by in raw.items():
        if len(by) != need:
            continue
        st = sorted(by)
        data[s, o, b, p].append((f, st, np.array([by[x][0] for x in st]), np.array([by[x][1] for x in st])))

    def matched(s, o, b, target, weight=None):
        traj = {}
        for p in ("M", "G2"):
            rows = data[s, o, b, p]
            w = np.array([1.0 if weight is None else weight.get(f, 0) for f, _, _, _ in rows])
            if w.sum() == 0:
                return None
            idx = 3 if p == "M" else 2
            traj[p] = sum(wi * r[idx] for wi, r in zip(w, rows)) / w.sum()
        lx, ys = np.log(np.clip(traj["M"], 1e-7, None)), traj["G2"]
        for k in range(len(lx) - 1):
            if lx[k] >= math.log(target) >= lx[k + 1]:
                t = (lx[k] - math.log(target)) / (lx[k] - lx[k + 1]) if lx[k] != lx[k + 1] else 0
                return float(ys[k] + t * (ys[k + 1] - ys[k]))
        return None

    rng = np.random.default_rng(20261025)
    res, lines = {}, [f"G2 accuracy (%) at matched M gold NLL, level L{a.level}; per block AdamW / Muon; mean difference "
                      "with a two-way (blocks, families) bootstrap 95% CI", "",
                      "| source | M NLL | blocks (AdamW / Muon) | mean AdamW | mean Muon | Muon - AdamW | skipped |",
                      "|---|---|---|---|---|---|---|"]
    for s in ("A", "M"):
        blocks = sorted({b for (s_, o, b, p) in data if s_ == s and all(data.get((s, x, b, q)) for x in ("adamw", "muon")
                                                                        for q in ("M", "G2"))})
        if not blocks:
            continue
        fams = {b: sorted({f for f, _, _, _ in data[s, "adamw", b, "M"]}) for b in blocks}
        for target in (1e-2, 1e-3):
            pt = {(o, b): matched(s, o, b, target) for o in ("adamw", "muon") for b in blocks}
            ok = [b for b in blocks if pt["adamw", b] is not None and pt["muon", b] is not None]
            fmt = lambda v: "n/r" if v is None else f"{v:.1f}"
            per = " ; ".join(f"{b}: {fmt(pt['adamw', b])} / {fmt(pt['muon', b])}" for b in blocks)
            if not ok:
                lines.append(f"| {s} | {target:g} | {per} | n/r | n/r | n/r | |")
                continue
            ma = float(np.mean([pt["adamw", b] for b in ok]))
            mm = float(np.mean([pt["muon", b] for b in ok]))
            draws, skipped = [], 0
            for _ in range(a.boot):
                bs = [blocks[i] for i in rng.choice(len(blocks), len(blocks))]
                diffs = []
                for b in bs:
                    w = collections.Counter(fams[b][i] for i in rng.choice(len(fams[b]), len(fams[b])))
                    x, y = matched(s, "muon", b, target, w), matched(s, "adamw", b, target, w)
                    if x is None or y is None:
                        diffs = None
                        break
                    diffs.append(x - y)
                if diffs is None:
                    skipped += 1
                    continue
                draws.append(np.mean(diffs))
            lo, hi = np.percentile(draws, [2.5, 97.5]) if draws else (float("nan"), float("nan"))
            res[f"{s}/{target:g}"] = {"blocks": {b: [pt["adamw", b], pt["muon", b]] for b in blocks}, "used_blocks": ok,
                                      "mean_adamw": ma, "mean_muon": mm, "diff": mm - ma, "ci95": [float(lo), float(hi)],
                                      "draws_skipped": skipped}
            lines.append(f"| {s} | {target:g} | {per} | {ma:.1f} | {mm:.1f} | {mm - ma:+.1f} [{lo:+.1f}, {hi:+.1f}] | "
                         f"{skipped} |")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "MATCHED_FIT.json").write_text(json.dumps(res, indent=1) + "\n")
    (a.out / "MATCHED_FIT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
