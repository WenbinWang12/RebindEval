"""VarTrace 520M spectral arms at matched training loss, for the 520M column of tab:vtspec.

The 520M spectral campaign finished on 2026-11-30, so that column need no longer be dashes. The
rule is the one `make_vt_followups.py` applies at 130M, copied rather than re-derived: per block,
Rebind (G2, valid derivation) is interpolated in log Train-gold-NLL between the two evaluation
steps where the NLL first falls through 1e-2, and the estimate is the mean over blocks.

The retained main-experiment blocks are arm-specific: `none`, `all` and p = 0 have all four, while
p = 0.5 and p = 1 have three. Block k0-o22 of those two arms is the learning-rate grid, which lives
in spectral_lr and is not a main-experiment cell. (The k0-o21 cells, stalled on 2026-12-01 and
restarted, completed on 2026-12-02 and are included.) The block count is reported per arm so the
table can state it.

Usage: python make_vt520_spectral.py figs/data figs
Output: figs/vt520_spectral_numbers.json, in the shape make_comp_table.py reads for 130M.
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

DATA, OUT = sys.argv[1], sys.argv[2]
TARGET = 1e-2


def matched(g):
    """Rebind where the Train gold NLL first falls through TARGET, interpolated in log NLL."""
    g = g.sort_values("step")
    lx, ys = np.log(np.maximum(g.M_nll.values, 1e-7)), g.G2_valid.values
    for k in range(len(lx) - 1):
        if lx[k] >= math.log(TARGET) >= lx[k + 1]:
            f = (lx[k] - math.log(TARGET)) / (lx[k] - lx[k + 1]) if lx[k] != lx[k + 1] else 0
            return (float(ys[k] + f * (ys[k + 1] - ys[k])),
                    float(np.interp(-math.log(TARGET), -lx, g.step.values)))
    return None, None


def main():
    cv = pd.read_csv(os.path.join(DATA, "vt520_spectral_curves.csv"))
    num = {}
    print("{:3s} {:14s} {:>9s} {:>7s}  {:>6s}  {}".format(
        "src", "arm", "matched", "final", "blocks", "per block"))
    print("-" * 78)
    for (src, arm), g in cv.groupby(["source", "arm"]):
        per = {b: matched(gb) for b, gb in g.groupby("block")}
        missed = [b for b, v in per.items() if v[0] is None]
        if missed:
            # a run that never reaches the target cannot be read at matched loss; say so rather
            # than silently dropping it
            print("  {} {}: blocks {} never reach NLL {}".format(src, arm, missed, TARGET))
            per = {b: v for b, v in per.items() if v[0] is not None}
            if not per:
                continue
        fin = g[g.step == g.step.max()]
        num["spectral/{}/{}".format(src, arm)] = {
            "matched": float(np.mean([v[0] for v in per.values()])),
            "matched_step": float(np.mean([v[1] for v in per.values()])),
            "per_block": {b: v[0] for b, v in per.items()},
            "final": float(fin.G2_valid.mean()),
            "final_G1": float(fin.G1_valid.mean()),
            "blocks": len(per), "target_nll": TARGET,
        }
        e = num["spectral/{}/{}".format(src, arm)]
        print("{:3s} {:14s} {:>9.2f} {:>7.2f}  {:>6d}  {}".format(
            src, arm, e["matched"], e["final"], e["blocks"],
            {b: round(v, 1) for b, v in e["per_block"].items()}))

    json.dump(num, open(os.path.join(OUT, "vt520_spectral_numbers.json"), "w"), indent=1)
    print()
    for src in ("A", "M"):
        got = {k.split("/")[-1]: v["matched"] for k, v in num.items() if k.startswith("spectral/" + src)}
        if "all" in got and "spectral_p1" in got:
            print("  {} source: p=1 {:.1f} against Muon-on-all {:.1f}  => {:+.1f} points".format(
                src, got["spectral_p1"], got["all"], got["spectral_p1"] - got["all"]))


if __name__ == "__main__":
    main()
