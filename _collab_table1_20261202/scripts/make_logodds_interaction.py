"""The rebinding interaction in log-odds, per block, with two-way cluster-bootstrap intervals.

The reviewer of 2026-11-29 computed this from the rounded block means printed in the tables and
asked for it to be redone from the per-block data with intervals. This does that.

Why log-odds and not points. At the final step Seen is close to its ceiling (VarTrace 1.2B reaches
97.6%), so a difference in points is compressed there and a reviewer can answer that the
interaction is a ceiling effect. Early in training Rebind is near its floor and points are
compressed at the other end. The log-odds difference is not compressed at either end, and the
project already reports BioFacts, TwoHop and the coverage variant in log-odds, so this is the
paper's own scale rather than a new one.

The estimator is the one `supp_analyze.py` uses for those experiments, applied to this quantity:

    per block, pool the items of a probe over its tiers;
    D(probe) = logit(Muon) - logit(AdamW), with 0.5 added to both counts (Haldane-Anscombe), which
               keeps D finite when a cell is at 0 or 100%;
    interaction = D(G2) - D(G1);
    the estimate is the mean of the interaction over blocks.

Interval: a two-way cluster bootstrap over families and blocks, the clusters this design actually
has -- families are reused across blocks, so resampling items alone would understate the spread.
Families and blocks are resampled independently with replacement; the reported interval is the
2.5th and 97.5th percentile of the resampled estimate.

Item counts are reconstructed from the unit accuracies: each unit of M, G1 and CF holds 16 items
and each unit of G2 holds 8, which is checked against `vt_scale_scorings_summary.csv` (its
`n_items` is the four blocks pooled) and asserted here rather than assumed.

Usage: python make_logodds_interaction.py figs/data figs
Output: figs/logodds_interaction.json and a printed table.
"""
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

DATA, OUT = sys.argv[1], sys.argv[2]
SCALES = ["130m", "300m", "520m", "1.2b"]
LABEL = {"130m": "130M", "300m": "300M", "520m": "520M", "1.2b": "1.2B"}
FILES = {"130m": "vt_130m_rescore_units.csv", "300m": "vt_300m_rescore_units.csv",
         "520m": "vt_520m_rescore_units.csv", "1.2b": "vt1p2b_rescore_units.csv"}
ITEMS = {"M": 16, "G1": 16, "CF": 16, "G2": 8}
BOOT = 10000
SEED = 20261129


def logit(k, n):
    """Haldane-Anscombe: add 0.5 to both counts so the value is finite at 0 and at n."""
    return math.log((k + 0.5) / (n - k + 0.5))


def load(scale):
    """rows -> (block, source, optimizer, probe, family) -> [successes, items]"""
    path = os.path.join(DATA, FILES[scale])
    acc = defaultdict(lambda: [0.0, 0])
    for r in csv.DictReader(open(path)):
        probe = r["probe"]
        if probe not in ITEMS:
            continue
        n = ITEMS[probe]
        k = float(r["acc"]) * n
        # the accuracy must be a whole number of items, or the item count is wrong
        if abs(k - round(k)) > 1e-6:
            raise SystemExit("REFUSING: {} {} acc {} is not a whole number of {} items".format(
                scale, probe, r["acc"], n))
        block = (r["rotation"], r["seed"])
        key = (block, r["source"], r["optimizer"], probe, r["family"])
        acc[key][0] += round(k)
        acc[key][1] += n
    return acc


def interaction(acc, blocks, families, source):
    """Mean over blocks of [logit(M,G2)-logit(A,G2)] - [logit(M,G1)-logit(A,G1)]."""
    per = []
    for b in blocks:
        d = {}
        for probe in ("G1", "G2"):
            for opt in ("adamw", "muon"):
                k = n = 0
                for f in families:
                    kk, nn = acc.get((b, source, opt, probe, f), (0, 0))
                    k += kk
                    n += nn
                if n == 0:
                    return None
                d[(probe, opt)] = logit(k, n)
        per.append((d[("G2", "muon")] - d[("G2", "adamw")])
                   - (d[("G1", "muon")] - d[("G1", "adamw")]))
    return float(np.mean(per))


def main():
    # the item counts are checked against the summary before anything is computed
    summary = list(csv.DictReader(open(os.path.join(DATA, "vt_scale_scorings_summary.csv"))))
    out = {}
    rng = np.random.default_rng(SEED)

    print("{:6s} {:7s} {:>9s}  {:>18s}   {}".format(
        "scale", "source", "interaction", "95% interval", "blocks"))
    print("-" * 68)

    for scale in SCALES:
        acc = load(scale)
        blocks = sorted({k[0] for k in acc})
        families = sorted({k[4] for k in acc})
        for probe, per_unit in (("G1", 16), ("G2", 8)):
            got = sum(n for (b, s, o, p, f), (k, n) in acc.items()
                      if p == probe and s == "A" and o == "adamw")
            want = sum(int(r["n_items"]) for r in summary
                       if r["scale"] == scale and r["source"] == "A"
                       and r["optimizer"] == "adamw" and r["probe"] == probe)
            if got != want:
                raise SystemExit("REFUSING: {} {} reconstructed {} items, summary says {}".format(
                    scale, probe, got, want))

        for source in ("A", "M"):
            est = interaction(acc, blocks, families, source)
            if est is None:
                continue
            draws = []
            for _ in range(BOOT):
                bb = [blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]
                ff = [families[i] for i in rng.integers(0, len(families), len(families))]
                v = interaction(acc, bb, ff, source)
                if v is not None:
                    draws.append(v)
            lo, hi = np.percentile(draws, [2.5, 97.5])
            out["vt/{}/{}".format(scale, source)] = {
                "interaction_logodds": est,
                "ci95": [float(lo), float(hi)],
                "blocks": len(blocks), "families": len(families), "draws": len(draws),
            }
            print("{:6s} {:7s} {:>9.3f}  [{:>7.3f}, {:>7.3f}]   {}".format(
                LABEL[scale], source, est, lo, hi, len(blocks)))

    json.dump(out, open(os.path.join(OUT, "logodds_interaction.json"), "w"), indent=1)
    neg = sum(1 for v in out.values() if v["interaction_logodds"] < 0)
    excl = sum(1 for v in out.values() if v["ci95"][1] < 0)
    print()
    print("negative in {} of {} conditions; interval excludes zero in {}".format(
        neg, len(out), excl))


if __name__ == "__main__":
    main()
