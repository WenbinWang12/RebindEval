"""Two-way cluster-bootstrap intervals for every cell of Table 1, so its colours stop being thresholds.

Table 1 currently colours by hand-chosen lines: parity within 3 points, a deficit of 15-25 points,
a deficit over 25, a floor below 25%. The 15-point line is the worst of them -- the measured
deficits run 13.5, 14.1, 15.0, 15.1, so two cells differing by 0.9 points land on opposite sides,
and the paper's own measurement of run-to-run noise at a fixed configuration is about 10 points.
A line there is deciding something the data cannot support.

The paper already has a better rule and uses it everywhere else. `make_storage_table.py` tints a
cell "when its 95% interval excludes zero, by the direction of the effect", and tab:biofacts and
tab:twohop do the same. That file also records why Table 1 was the exception: "The rebinding column
has no intervals yet (means over four blocks) and is tinted by its sign." This supplies the missing
intervals, so Table 1 can follow the paper's own convention instead of a threshold.

Estimator, matching `supp_analyze.py` and `make_logodds_interaction.py`:
  per block, pool a probe's items over its tiers; the gap is Muon minus AdamW in points;
  the estimate is the mean of the gap over blocks;
  the interval is a two-way cluster bootstrap over families and blocks (families recur across
  blocks, so resampling items alone understates the spread), 10000 draws, 2.5/97.5 percentiles.

Usage: python make_table1_intervals.py figs/data figs
Output: figs/table1_intervals.json, and a printed comparison of the two colouring rules.
"""
import csv
import json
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


def load(scale):
    acc = defaultdict(lambda: [0, 0])
    for r in csv.DictReader(open(os.path.join(DATA, FILES[scale]))):
        probe = r["probe"]
        if probe not in ITEMS:
            continue
        n = ITEMS[probe]
        k = float(r["acc"]) * n
        if abs(k - round(k)) > 1e-6:
            raise SystemExit("REFUSING: {} {} acc {} is not a whole number of {} items".format(
                scale, probe, r["acc"], n))
        key = ((r["rotation"], r["seed"]), r["source"], r["optimizer"], probe, r["family"])
        acc[key][0] += int(round(k))
        acc[key][1] += n
    return acc


def gap(acc, blocks, families, source, probe):
    """Mean over blocks of (Muon - AdamW) in points, items pooled over tiers within a block."""
    per = []
    for b in blocks:
        rate = {}
        for opt in ("adamw", "muon"):
            k = n = 0
            for f in families:
                kk, nn = acc.get((b, source, opt, probe, f), (0, 0))
                k += kk
                n += nn
            if n == 0:
                return None
            rate[opt] = 100.0 * k / n
        per.append(rate["muon"] - rate["adamw"])
    return float(np.mean(per))


def main():
    rng = np.random.default_rng(SEED)
    out = {}
    print("{:6s} {:3s} {:5s} {:>8s}  {:>17s}  {:>22s}  {}".format(
        "scale", "src", "probe", "gap", "95% interval", "current colour rule", "interval rule"))
    print("-" * 104)

    for scale in SCALES:
        acc = load(scale)
        blocks = sorted({k[0] for k in acc})
        families = sorted({k[4] for k in acc})
        for source in ("A", "M"):
            for probe in ("M", "G1", "G2"):
                est = gap(acc, blocks, families, source, probe)
                if est is None:
                    continue
                draws = []
                for _ in range(BOOT):
                    bb = [blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]
                    ff = [families[i] for i in rng.integers(0, len(families), len(families))]
                    v = gap(acc, bb, ff, source, probe)
                    if v is not None:
                        draws.append(v)
                lo, hi = (float(x) for x in np.percentile(draws, [2.5, 97.5]))
                excl = hi < 0 or lo > 0

                # what the current hand-chosen lines would say
                if probe in ("M", "G1"):
                    cur = "parity" if abs(est) <= 3 else "none"
                else:
                    d = -est
                    cur = "red" if d > 25 else ("yellow" if d >= 15 else "none")
                new = ("AdamW higher" if hi < 0 else "Muon higher") if excl else "no tint"

                out["vt/{}/{}/{}".format(scale, source, probe)] = {
                    "gap_points": est, "ci95": [lo, hi], "excludes_zero": excl,
                    "blocks": len(blocks), "families": len(families),
                }
                flag = "  <--" if (cur != "none") != excl else ""
                print("{:6s} {:3s} {:5s} {:>8.1f}  [{:>6.1f}, {:>6.1f}]  {:>22s}  {}{}".format(
                    LABEL[scale], source, probe, est, lo, hi, cur, new, flag))

    json.dump(out, open(os.path.join(OUT, "table1_intervals.json"), "w"), indent=1)
    g2 = {k: v for k, v in out.items() if k.endswith("/G2")}
    print()
    print("Rebind (G2): {} of {} gaps are negative; {} have an interval excluding zero".format(
        sum(1 for v in g2.values() if v["gap_points"] < 0), len(g2),
        sum(1 for v in g2.values() if v["excludes_zero"])))


if __name__ == "__main__":
    main()
