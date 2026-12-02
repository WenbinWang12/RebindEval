"""Table 1: VarTrace 1.2B, fixed-budget protocol (682 steps), semantic scoring.

Usage: python make_table1.py figs/data figs
Input : vt1p2b_rescore_units.csv  (= RR_VARTRACE_RESCORE_20261025/1.2b/VT_RESCORE_UNITS.csv,
        reproduced byte for byte by rerunning vt_rescore.py on the part02 outputs)
        columns: cell, source, optimizer, rotation, seed, probe, unit, family, level, acc
        acc = valid-derivation rate of one evaluation unit in one run.
Output: table2_vt1p2b.json (numbers typeset in Table 1; file name kept for provenance)
Accuracy of a set = mean over its (block, unit) records. Intervals: 95% percentile (draws in which a tier has no unit are skipped),
two-way cluster bootstrap that resamples families and blocks independently, 2,000 draws,
optimizers paired within (block, family).
"""
import csv
import json
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA, OUT = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(20261118)
NB = 2000
rows = list(csv.DictReader(open(f"{DATA}/vt1p2b_rescore_units.csv")))
blocks = sorted({f"k{r['rotation']}-o{r['seed']}" for r in rows})
fams = sorted({r["family"] for r in rows})
assert len(blocks) == 4 and len(fams) == 16

# cube[(src, opt, probe, level)] -> array [block, family] of (sum, count) over units
def build(level_filter):
    acc = defaultdict(lambda: np.zeros((len(blocks), len(fams), 2)))
    for r in rows:
        if level_filter is not None and r["level"] != level_filter:
            continue
        b = blocks.index(f"k{r['rotation']}-o{r['seed']}")
        f = fams.index(r["family"])
        a = acc[(r["source"], r["optimizer"], r["probe"])]
        a[b, f, 0] += float(r["acc"])
        a[b, f, 1] += 1
    return acc


def mean(a, bi=None, fi=None):
    if bi is not None:
        a = a[bi][:, fi]
    n = a[..., 1].sum()
    return 100 * a[..., 0].sum() / n if n else np.nan   # a tier can be absent from a draw


def boot(stat):
    out = []
    for _ in range(NB):
        bi = rng.integers(0, len(blocks), len(blocks))
        fi = rng.integers(0, len(fams), len(fams))
        v = stat(bi, fi)
        if not np.isnan(v):
            out.append(v)
    assert len(out) >= 0.95 * NB, len(out)
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


res = {}
for lev in [None, "0", "1", "2", "3"]:
    cube = build(lev)
    key = "pooled" if lev is None else f"L{lev}"
    for src in "AM":
        d = {}
        for pr in ["M", "G1", "G2"]:
            ad, mu = cube[(src, "adamw", pr)], cube[(src, "muon", pr)]
            d[pr] = {"adamw": mean(ad), "muon": mean(mu),
                     "adamw_ci": boot(lambda b, f: mean(ad, b, f)),
                     "muon_ci": boot(lambda b, f: mean(mu, b, f)),
                     "delta": mean(mu) - mean(ad),
                     "delta_ci": boot(lambda b, f: mean(mu, b, f) - mean(ad, b, f))}
        g1a, g1m = cube[(src, "adamw", "G1")], cube[(src, "muon", "G1")]
        g2a, g2m = cube[(src, "adamw", "G2")], cube[(src, "muon", "G2")]
        d["interaction"] = {
            "value": (mean(g2m) - mean(g2a)) - (mean(g1m) - mean(g1a)),
            "ci": boot(lambda b, f: (mean(g2m, b, f) - mean(g2a, b, f)) - (mean(g1m, b, f) - mean(g1a, b, f)))}
        res[f"{src}/{key}"] = d
json.dump(res, open(f"{OUT}/table2_vt1p2b.json", "w"), indent=1)

for k, d in res.items():
    print(k, {p: f"{d[p]['adamw']:.1f}/{d[p]['muon']:.1f} {d[p]['delta']:+.1f} "
                 f"[{d[p]['delta_ci'][0]:+.1f},{d[p]['delta_ci'][1]:+.1f}]" for p in ["M", "G1", "G2"]},
          f"I={d['interaction']['value']:+.1f} [{d['interaction']['ci'][0]:+.1f},{d['interaction']['ci'][1]:+.1f}]")
