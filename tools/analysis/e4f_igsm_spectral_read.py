"""E4F spectral arms on iGSM above 130M: Rebind (G2) at matched fit and at the final step, per scale and source.

Read-only. The estimator is the registered one (DESIGN_E4F.json, primary_quantities/spectral), which is the E4S
reading; the two functions `matched` and `final` and the bootstrap are copied from e4s_analyze.py, not re-derived:

    level     the most frequent level (level 0); with --level all, all levels merged (secondary)
    matched   per block, x = unit-mean M gold NLL and y = unit-mean G2 official accuracy at every evaluation step;
              y interpolated linearly in log x between the two steps where x first falls through the target
              (1e-3 primary, 1e-2 secondary); undefined if the target is not reached
    final     unit-mean G2 official accuracy at the last evaluation step
    interval  two-way bootstrap, families and blocks resampled independently with replacement, 2000 draws, seed
              20261121; within a draw the same family weights and the same blocks apply to every arm; a per-block
              value that is undefined in a draw is skipped, and a draw with no defined block is counted as skipped

Arms: adamw = the `none` component cell, muon = the `all` component cell (the references the design names),
spectral_p0 at the Muon rate, and spectral_p05 / spectral_p1 at the rate of the scale's decision file. On block
k0-o22 the cell of spectral_p05 / spectral_p1 is the grid cell the decision names (`best_cell`); an unresolved
case has no cell on any block.

A block enters a source's means only if every arm that exists for that source at that scale is present in it with
all evaluation steps, so every mean of a column is over the same blocks. Blocks left out are listed with the arms
they hold.

    python -I e4f_igsm_spectral_read.py --out <dir> --decision 300m=<json> --decision 520m=<json> ...
           --curves <curves_long.csv[.gz]> [--curves ...]

Every curves file is a curves_long.csv of the unmodified analyze_e1.py (or of e4f_pkg_curves.py, which is checked
against it) with a first column `campaign` = "<size>/<stage>/<block>".
"""
import argparse
import collections
import csv
import gzip
import hashlib
import io
import json
import math
import re
from pathlib import Path

import numpy as np

SEED = 20261121
DRAWS = 2000
ARMS = ("muon", "spectral_p0", "spectral_p05", "spectral_p1", "adamw")
CELL = re.compile(r"^e4f-igsm-[0-9a-z]+-(A|M)-(.+)-(k\d-o\d\d)$")


def open_text(path):
    raw = gzip.open(path, "rb").read() if str(path).endswith(".gz") else Path(path).read_bytes()
    return raw, io.StringIO(raw.decode("utf-8"))


def mean_w(vals, w, idx):
    """e4s_analyze.mean_w: mean of field idx over rows, each row weighted by the draw count of its family."""
    ws = np.array([w.get(v[2], 0.0) for v in vals]) if w is not None else np.ones(len(vals))
    if ws.sum() == 0:
        return None
    return float(np.average([v[idx] for v in vals], weights=ws))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", action="append", required=True)
    ap.add_argument("--decision", action="append", required=True, help="<size>=<decision json>")
    ap.add_argument("--level", default="0", help="0 (primary) or all")
    ap.add_argument("--drop", action="append", default=[], help="<campaign>@<curves file name>: leave these rows out "
                    "(a block that was run twice must be read from one named run)")
    ap.add_argument("--tag", default="", help="suffix of the output file names")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    best, resolved, inputs = {}, {}, {"curves": {}, "decisions": {}}
    for item in a.decision:
        size, path = item.split("=", 1)
        raw = Path(path).read_bytes()
        dec = json.loads(raw)["decision"]
        inputs["decisions"][size] = {"path": Path(path).as_posix(), "sha256": hashlib.sha256(raw).hexdigest()}
        for case, v in dec.items():
            src, arm = case.split("/")
            if v.get("best_cell"):
                best[v["best_cell"]] = (size, src, arm)
                resolved.setdefault(size, {}).setdefault(src, set()).add(arm)
        for src in "AM":
            resolved.setdefault(size, {}).setdefault(src, set())

    # (size, block, source, arm) -> probe -> step -> [(acc, nll, family)]
    store = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    origin = {}
    drop = {tuple(x.split("@", 1)) for x in a.drop}
    dropped = collections.Counter()
    for path in a.curves:
        raw, text = open_text(path)
        fname = Path(path).name
        inputs["curves"][fname] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        for r in csv.DictReader(text):
            if (r["campaign"], fname) in drop:
                dropped[f"{r['campaign']}@{fname}"] += 1
                continue
            size, stage, block = r["campaign"].split("/")
            if size not in resolved or r["probe"] not in ("M", "G2"):
                continue
            if a.level != "all" and r["level"] != a.level:
                continue
            m = CELL.match(r["cell"])
            if not m or m.group(3) != block or m.group(1) != r["source"]:
                raise SystemExit(f"unexpected cell {r['cell']} in {r['campaign']}")
            src, mid = m.group(1), m.group(2)
            if stage == "components":
                arm = {"none": "adamw", "all": "muon"}.get(mid)
            elif stage == "spectral":
                arm = mid if mid == "spectral_p0" or mid in resolved[size][src] else None
                if mid not in ("spectral_p0", "spectral_p05", "spectral_p1"):
                    raise SystemExit(f"unexpected spectral cell {r['cell']}")
            elif stage.startswith("spectral_lr"):
                arm = best[r["cell"]][2] if r["cell"] in best else None
            else:
                raise SystemExit(f"unexpected stage {stage}")
            if arm is None:
                continue
            key = (size, block, src, arm)
            who = (r["cell"], r["campaign"], fname)
            if origin.setdefault(key, who) != who:
                raise SystemExit(f"{key} is supplied twice: {origin[key]} and {who}")
            store[key][r["probe"]][int(r["step"])].append((float(r["acc"]), float(r["nll"]), r["family"]))

    for x in a.drop:
        if not dropped[x]:
            raise SystemExit(f"--drop {x} matched no row")
    inputs["dropped_rows"] = dict(dropped)
    res = {"schema": "e4f-igsm-spectral-reading-v1", "level": a.level, "seed": SEED, "draws": DRAWS, "sizes": {}}
    L = ["# E4F spectral arms on iGSM above 130M: Rebind at matched fit and at the final step", "",
         f"Level: {'most frequent (level 0)' if a.level == '0' else a.level}; official solution check; "
         "unit-mean; percent. Intervals: two-way bootstrap (families, blocks), 2000 draws.", ""]
    for size in sorted(resolved, key=lambda s: float(s.rstrip("mb")) * (1000 if s.endswith("b") else 1)):
        steps_all = sorted({t for k, v in store.items() if k[0] == size for p in v.values() for t in p})
        if not steps_all:
            continue
        out_size = res["sizes"].setdefault(size, {})
        L += [f"## {size}", ""]
        for src in "AM":
            want = ["muon", "spectral_p0"] + [x for x in ("spectral_p05", "spectral_p1") if x in resolved[size][src]] + ["adamw"]
            blocks_seen = sorted({k[1] for k in store if k[0] == size and k[2] == src})
            have = {}
            for b in blocks_seen:
                have[b] = [arm for arm in want if all(
                    sorted(store[(size, b, src, arm)][p]) == steps_all for p in ("M", "G2"))]
            blocks = [b for b in blocks_seen if have[b] == want]
            left = {b: have[b] for b in blocks_seen if b not in blocks}

            def matched(arm, blk, target, w):
                xs, ys = [], []
                for t in steps_all:
                    m, g = store[(size, blk, src, arm)]["M"].get(t), store[(size, blk, src, arm)]["G2"].get(t)
                    if not m or not g:
                        continue
                    x, y = mean_w(m, w, 1), mean_w(g, w, 0)
                    if x is None or y is None:
                        return None
                    xs.append(max(x, 1e-7))
                    ys.append(100 * y)
                lx = np.log(xs)
                for k in range(len(lx) - 1):
                    if lx[k] >= math.log(target) >= lx[k + 1]:
                        f = (lx[k] - math.log(target)) / (lx[k] - lx[k + 1]) if lx[k] != lx[k + 1] else 0
                        return ys[k] + f * (ys[k + 1] - ys[k])
                return None

            def final(arm, blk, w):
                y = mean_w(store[(size, blk, src, arm)]["G2"][steps_all[-1]], w, 0)
                return None if y is None else 100 * y

            def final_family_mean(arm, blk):
                by = collections.defaultdict(list)
                for acc, _, fam in store[(size, blk, src, arm)]["G2"][steps_all[-1]]:
                    by[fam].append(acc)
                return 100 * float(np.mean([np.mean(v) for v in by.values()]))

            entry = {"arms": want, "blocks": blocks, "blocks_left_out": left,
                     "cells": {b: {arm: origin[(size, b, src, arm)][0] for arm in want} for b in blocks},
                     "campaigns": {b: {arm: origin[(size, b, src, arm)][1] for arm in want} for b in blocks},
                     "files": {b: {arm: origin[(size, b, src, arm)][2] for arm in want} for b in blocks},
                     "abs": {}, "minus_muon": {}, "final_family_mean": {}, "final_train_nll": {}}
            out_size[src] = entry
            if not blocks:
                L += [f"Source {src}: no complete block. Left out: {left}", ""]
                continue
            fams = sorted({v[2] for b in blocks for arm in want for p in ("M", "G2")
                           for rows in store[(size, b, src, arm)][p].values() for v in rows})
            rng = np.random.default_rng(SEED)
            draws = [({fams[i]: c for i, c in enumerate(np.bincount(rng.integers(0, len(fams), len(fams)),
                                                                     minlength=len(fams)))},
                      [blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]) for _ in range(DRAWS)]
            full_draw = (None, blocks)

            def boot(fn):
                def est(draw):
                    w, bl = draw
                    vals = [fn(b, w) for b in bl]
                    vals = [v for v in vals if v is not None]
                    return float(np.mean(vals)) if vals else None
                e = est(full_draw)
                ds = [est(d) for d in draws]
                ok = [x for x in ds if x is not None]
                per = {b: fn(b, None) for b in blocks}
                if e is None or not ok:
                    return {"estimate": e, "ci95": None, "draws_skipped": len(ds) - len(ok), "per_block": per,
                            "blocks_defined": sum(v is not None for v in per.values())}
                lo, hi = np.percentile(ok, [2.5, 97.5])
                return {"estimate": e, "ci95": [float(lo), float(hi)], "draws_skipped": len(ds) - len(ok),
                        "per_block": per, "blocks_defined": sum(v is not None for v in per.values())}

            diff = lambda x, y: None if x is None or y is None else x - y
            for arm in want:
                entry["abs"][arm] = {
                    "matched_1e-3": boot(lambda b, w, arm=arm: matched(arm, b, 1e-3, w)),
                    "matched_1e-2": boot(lambda b, w, arm=arm: matched(arm, b, 1e-2, w)),
                    "final": boot(lambda b, w, arm=arm: final(arm, b, w))}
                entry["final_family_mean"][arm] = {b: final_family_mean(arm, b) for b in blocks}
                entry["final_train_nll"][arm] = {
                    b: mean_w(store[(size, b, src, arm)]["M"][steps_all[-1]], None, 1) for b in blocks}
                if arm != "muon":
                    entry["minus_muon"][arm] = {
                        "matched_1e-3": boot(lambda b, w, arm=arm: diff(matched(arm, b, 1e-3, w), matched("muon", b, 1e-3, w))),
                        "matched_1e-2": boot(lambda b, w, arm=arm: diff(matched(arm, b, 1e-2, w), matched("muon", b, 1e-2, w))),
                        "final": boot(lambda b, w, arm=arm: diff(final(arm, b, w), final("muon", b, w)))}
            est = lambda arm, q: entry["abs"].get(arm, {}).get(q, {}).get("estimate")
            order = {}
            for q in ("matched_1e-3", "matched_1e-2", "final"):
                seq = [est(arm, q) for arm in ("spectral_p1", "spectral_p05", "spectral_p0") if arm in want]
                order[q] = None if any(v is None for v in seq) else all(seq[i] >= seq[i + 1] for i in range(len(seq) - 1))
            entry["ordered_p1_p05_p0"] = order

            f1 = lambda v: "n/r" if v is None else f"{v:.1f}"
            ci = lambda r: "n/r" if r["estimate"] is None else (
                f"{r['estimate']:+.1f}" + ("" if r["ci95"] is None else f" [{r['ci95'][0]:+.1f}, {r['ci95'][1]:+.1f}]"))
            L += [f"Source {src}: blocks {', '.join(blocks)} ({len(blocks)})"
                  + (f"; left out {left}" if left else ""), "",
                  "| arm | matched 1e-3 (blocks reaching it) | matched 1e-2 | final | arm - Muon, matched 1e-3 | arm - Muon, final |",
                  "|---|---|---|---|---|---|"]
            for arm in want:
                ab = entry["abs"][arm]
                mm = entry["minus_muon"].get(arm)
                L.append(f"| {arm} | {f1(ab['matched_1e-3']['estimate'])} ({ab['matched_1e-3']['blocks_defined']}/{len(blocks)}) "
                         f"| {f1(ab['matched_1e-2']['estimate'])} ({ab['matched_1e-2']['blocks_defined']}/{len(blocks)}) "
                         f"| {f1(ab['final']['estimate'])} "
                         f"| {'' if mm is None else ci(mm['matched_1e-3'])} | {'' if mm is None else ci(mm['final'])} |")
            L += ["", "Per block, matched 1e-3 / final: " + "; ".join(
                f"{arm}: " + ", ".join(f"{b} {f1(entry['abs'][arm]['matched_1e-3']['per_block'][b])}/"
                                       f"{f1(entry['abs'][arm]['final']['per_block'][b])}" for b in blocks)
                for arm in want), "", f"Ordered p1 >= p05 >= p0: {order}", ""]
    res["inputs"] = inputs
    a.out.mkdir(parents=True, exist_ok=True)
    suffix = ("" if a.level == "0" else f"_level_{a.level}") + a.tag
    (a.out / f"E4F_IGSM_SPECTRAL_RESULTS{suffix}.json").write_text(json.dumps(res, indent=1) + "\n", newline="\n")
    (a.out / f"E4F_IGSM_SPECTRAL_RESULTS{suffix}.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
