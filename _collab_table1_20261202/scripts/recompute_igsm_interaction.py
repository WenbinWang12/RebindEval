"""The iGSM log-odds interaction at the top tier and over all four tiers, by one estimator.

Why: figs/igsm_logodds_interaction.json and figs/igsm_logodds_300m_520m.json are computed by
make_igsm_logodds.py from `igsm_toptier_final_units.csv`, i.e. the most frequent tier only, while
Table 1's iGSM "All" column averages the four tiers. The two readings therefore answer different
questions, and the collaborator asked whether that is so and what the all-tier number is.

Estimator, verbatim from make_igsm_logodds.py so the two columns stay comparable:
  per block, pool a probe's items over its families;
  D(probe) = logit(Muon) - logit(AdamW), 0.5 added to both counts (Haldane-Anscombe);
  interaction = D(G2) - D(G1); the estimate is the mean over blocks;
  interval = two-way cluster bootstrap over families and blocks, 10000 draws, 2.5/97.5 percentiles.

The only thing that changes between the two columns is which tiers enter the pool. `--tiers top`
keeps level 0; `--tiers all` keeps all four, pooling their counts within a block exactly as the
top-tier reading pools families.

A note on the family count, which is a consequence and not a choice: a family's tier shifts with
the rotation, so each rotation places 4 of the 16 families in the top tier. A set of blocks that
uses rotations k0 and k2 therefore has 8 distinct families at the top tier and all 16 once the
tiers are pooled; the 130M Muon-source set, which covers all four rotations, has 16 either way.

Usage: python -I recompute_igsm_interaction.py <igsm_table1_family.csv> <out json> [--draws N]
"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path

import numpy as np

BOOT = 10000
SEED = 20261130


def logit(k, n):
    return math.log((k + 0.5) / (n - k + 0.5))


def interaction(acc, blocks, families):
    """Mean over blocks of [logit(Muon)-logit(AdamW)]_G2 - [...]_G1, counts pooled over families."""
    per = []
    for b in blocks:
        d = {}
        for probe in ("G2", "G1"):
            for opt in ("adamw", "muon"):
                k = n = 0
                for f in families:
                    kk, nn = acc.get((b, opt, probe, f), (0, 0))
                    k += kk
                    n += nn
                if n == 0:
                    return None
                d[(probe, opt)] = logit(k, n)
        per.append((d[("G2", "muon")] - d[("G2", "adamw")])
                   - (d[("G1", "muon")] - d[("G1", "adamw")]))
    return float(np.mean(per)) if per else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("units")
    ap.add_argument("out")
    ap.add_argument("--draws", type=int, default=BOOT)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.units)))
    out = {}
    print("%-6s %-4s %-6s %12s  %-20s %7s %8s" %
          ("scale", "src", "tiers", "interaction", "95% interval", "blocks", "families"))
    print("-" * 74)
    for scale in ("130m", "300m", "520m", "1.2b"):
        for src in ("A", "M"):
            for which in ("top", "all"):
                acc = collections.defaultdict(lambda: [0, 0])
                for r in rows:
                    if r["scale"] != scale or r["source"] != src:
                        continue
                    if r["probe"] not in ("G1", "G2"):
                        continue
                    if which == "top" and r["tier"] != "0":
                        continue
                    key = (r["block"], r["optimizer"], r["probe"], r["family"])
                    acc[key][0] += int(r["correct"])
                    acc[key][1] += int(r["n"])
                if not acc:
                    continue
                acc = {k: tuple(v) for k, v in acc.items()}
                blocks = sorted({k[0] for k in acc})
                families = sorted({k[3] for k in acc})
                est = interaction(acc, blocks, families)
                if est is None:
                    continue
                rng = np.random.default_rng(SEED)
                draws = []
                for _ in range(a.draws):
                    bb = [blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]
                    ff = [families[i] for i in rng.integers(0, len(families), len(families))]
                    v = interaction(acc, bb, ff)
                    if v is not None:
                        draws.append(v)
                lo, hi = (float(x) for x in np.percentile(draws, [2.5, 97.5]))
                out["igsm/%s/%s/%s" % (scale, src, which)] = {
                    "interaction_logodds": est, "ci95": [lo, hi],
                    "excludes_zero": hi < 0 or lo > 0,
                    "blocks": len(blocks), "families": len(families),
                    "tiers": [0] if which == "top" else [0, 1, 2, 3],
                    "draws_used": len(draws),
                }
                print("%-6s %-4s %-6s %12.3f  [%7.3f, %7.3f] %7d %8d"
                      % (scale, src, which, est, lo, hi, len(blocks), len(families)))
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print()
    n_top = sum(1 for k, v in out.items() if k.endswith("/top") and v["excludes_zero"])
    n_all = sum(1 for k, v in out.items() if k.endswith("/all") and v["excludes_zero"])
    print("intervals excluding zero: %d of %d at the top tier, %d of %d over all tiers"
          % (n_top, sum(1 for k in out if k.endswith("/top")),
             n_all, sum(1 for k in out if k.endswith("/all"))))


if __name__ == "__main__":
    main()
