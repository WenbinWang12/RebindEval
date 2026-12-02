"""The iGSM rebinding interaction in log-odds, per block, with cluster-bootstrap intervals.

The collaborator asked for the iGSM column of the log-odds table to be recomputed from per-block
data, having estimated it from rounded block means. This is the iGSM counterpart of
`make_logodds_interaction.py`, using the same estimator so the two tasks are comparable.

Only 130M and 1.2B are produced: `igsm_toptier_final_units.csv` holds those two scales. The 300M
and 520M per-block unit files are not in figs/data and would have to be exported from the campaign
trees before the middle two rows can be filled.

The reading is the most frequent tier, official solution check, final step, which is the estimator
the iGSM tables use throughout. Items per unit are reconstructed from the unit accuracies and
asserted to be whole numbers rather than assumed.

Estimator, as in supp_analyze.py:
  per block, pool a probe's items over its families;
  D(probe) = logit(Muon) - logit(AdamW) with 0.5 added to both counts (Haldane-Anscombe);
  interaction = D(G2) - D(G1); the estimate is the mean over blocks;
  interval = two-way cluster bootstrap over families and blocks, 10000 draws, 2.5/97.5 percentiles.

Usage: python make_igsm_logodds.py figs/data figs
Output: figs/igsm_logodds_interaction.json
"""
import csv
import json
import math
import os
import sys
from collections import defaultdict
from fractions import Fraction

import numpy as np

DATA, OUT = sys.argv[1], sys.argv[2]
SRC = "igsm_toptier_final_units.csv"
BOOT = 10000
SEED = 20261130


def logit(k, n):
    return math.log((k + 0.5) / (n - k + 0.5))


def load():
    """(scale, block, source, optimizer, probe, family) -> [successes, items]"""
    rows = list(csv.DictReader(open(os.path.join(DATA, SRC))))
    # the denominator of every accuracy tells us the items per unit; take the common multiple
    dens = {Fraction(r["official"]).limit_denominator(256).denominator for r in rows}
    per_unit = 1
    for d in dens:
        per_unit = per_unit * d // math.gcd(per_unit, d)
    if per_unit > 256:
        raise SystemExit("REFUSING: implied items per unit is {}, which is implausible".format(per_unit))
    acc = defaultdict(lambda: [0, 0])
    for r in rows:
        k = float(r["official"]) * per_unit
        if abs(k - round(k)) > 1e-6:
            raise SystemExit("REFUSING: official {} is not a whole number of {} items".format(
                r["official"], per_unit))
        key = (r["scale"], r["block"], r["source"], r["optimizer"], r["probe"], r["family"])
        acc[key][0] += int(round(k))
        acc[key][1] += per_unit
    return acc, per_unit


def interaction(acc, scale, blocks, families, source):
    per = []
    for b in blocks:
        d = {}
        for probe in ("G1", "G2"):
            for opt in ("adamw", "muon"):
                k = n = 0
                for f in families:
                    kk, nn = acc.get((scale, b, source, opt, probe, f), (0, 0))
                    k += kk
                    n += nn
                if n == 0:
                    return None
                d[(probe, opt)] = logit(k, n)
        per.append((d[("G2", "muon")] - d[("G2", "adamw")])
                   - (d[("G1", "muon")] - d[("G1", "adamw")]))
    return float(np.mean(per)) if per else None


def main():
    acc, per_unit = load()
    print("items per unit reconstructed from the accuracies: {}".format(per_unit))
    rng = np.random.default_rng(SEED)
    out = {}
    print()
    print("{:6s} {:3s} {:>12s}  {:>18s}  {}".format("scale", "src", "interaction", "95% interval", "blocks"))
    print("-" * 60)
    for scale in sorted({k[0] for k in acc}):
        for source in ("A", "M"):
            # blocks and families are taken per source: the two sources do not always cover the
            # same blocks (iGSM 130M has six for the AdamW source and twelve for the Muon source),
            # and taking the union would make every draw that hits a missing block return None
            blocks = sorted({k[1] for k in acc if k[0] == scale and k[2] == source})
            families = sorted({k[5] for k in acc if k[0] == scale and k[2] == source})
            if not blocks:
                continue
            est = interaction(acc, scale, blocks, families, source)
            if est is None:
                continue
            draws = []
            for _ in range(BOOT):
                bb = [blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]
                ff = [families[i] for i in rng.integers(0, len(families), len(families))]
                v = interaction(acc, scale, bb, ff, source)
                if v is not None:
                    draws.append(v)
            lo, hi = (float(x) for x in np.percentile(draws, [2.5, 97.5]))
            out["igsm/{}/{}".format(scale, source)] = {
                "interaction_logodds": est, "ci95": [lo, hi],
                "excludes_zero": hi < 0 or lo > 0,
                "blocks": len(blocks), "families": len(families),
            }
            print("{:6s} {:3s} {:>12.3f}  [{:>7.3f}, {:>7.3f}]  {}".format(
                scale, source, est, lo, hi, len(blocks)))

    json.dump(out, open(os.path.join(OUT, "igsm_logodds_interaction.json"), "w"), indent=1)
    print()
    print("negative in {} of {}; interval excludes zero in {}".format(
        sum(1 for v in out.values() if v["interaction_logodds"] < 0), len(out),
        sum(1 for v in out.values() if v["excludes_zero"])))
    print("300M and 520M need their per-block unit files exported before they can be added.")


if __name__ == "__main__":
    main()
