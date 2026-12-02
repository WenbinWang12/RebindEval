"""Per-unit data behind every iGSM cell of Table 1, with official-check counts.

Source: MuonPaperData_20261125_igsm_main_rescore/tables/IGSM_RESCORE_UNITS_final.csv, which was
counted directly from each run's final-step per-item outputs (M/G1/G2.jsonl at step 682) and checked
unit by unit against the evaluator's own COMPLETE.json summaries (0 mismatches over 108 cells and
117,504 item records).

This script only reshapes that file into the layout the collaborator asked for and verifies, against
figs/data/igsm_tiers.json, that it reproduces every published Table 1 iGSM cell.

Two granularities are written, because Table 1's estimator is unit-weighted and G2 carries two
report maps per family:
  igsm_table1_units.csv    one row per (scale, source, optimizer, set, tier, block, family, unit)
  igsm_table1_family.csv   the same collapsed over units, counts summed

`correct` is official_acc * n, asserted to be a whole number rather than rounded.

Usage: python -I build_igsm_table1_units.py <IGSM_RESCORE_UNITS_final.csv> <igsm_tiers.json> <out dir>
"""
import collections
import csv
import json
import sys
from pathlib import Path

SRC, TIERS, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

# Table 1 reads the AdamW source at 130M from the 6-block rerun at the E1-setting learning rates
# (AdamW 3e-4, Muon 3e-3), not from the 12-block original-rate set. Both are in the source file;
# picking the wrong one silently changes the 130M AdamW row, so the choice is explicit here.
SET = {("130m", "A"): "A_e1setting_lr_6blocks", ("130m", "M"): "M_main_12blocks"}
DEFAULT_SET = "main_4blocks"
SET_LABEL = {"M": "Train", "G1": "Seen", "G2": "Rebind"}
EXPOSURES = {0: 10240, 1: 512, 2: 128, 3: 32}   # level 0 is the most frequent tier


def main():
    rows = list(csv.DictReader(open(SRC)))
    kept, dropped = [], collections.Counter()
    for r in rows:
        want = SET.get((r["scale"], r["source"]), DEFAULT_SET)
        if r["set"] != want:
            dropped[(r["scale"], r["source"], r["set"])] += 1
            continue
        n = int(r["n"])
        k = float(r["official_acc"]) * n
        if abs(k - round(k)) > 1e-6:
            raise SystemExit("REFUSING: official_acc %s x n %d is not a whole number (%s)"
                             % (r["official_acc"], n, r["cell"]))
        lv = int(r["level"])
        kept.append({
            "scale": r["scale"], "source": r["source"], "optimizer": r["optimizer"],
            "set": SET_LABEL[r["probe"]], "probe": r["probe"],
            "tier": lv, "exposures": EXPOSURES[lv],
            "block": "k%s-o%s" % (r["rotation"], r["seed"][-2:]),
            "family": r["family"], "unit": r["unit"],
            "correct": int(round(k)), "n": n,
            "official_acc": r["official_acc"],
            "lr_set": r["set"], "main_lr": r["main_lr"], "cell": r["cell"], "step": r["step"],
        })

    cols = ["scale", "source", "optimizer", "set", "probe", "tier", "exposures", "block",
            "family", "unit", "correct", "n", "official_acc", "lr_set", "main_lr", "cell", "step"]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "igsm_table1_units.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in sorted(kept, key=lambda r: (r["scale"], r["source"], r["optimizer"], r["probe"],
                                             r["tier"], r["block"], r["family"], r["unit"])):
            w.writerow(r)

    fam = collections.defaultdict(lambda: [0, 0, set()])
    for r in kept:
        key = (r["scale"], r["source"], r["optimizer"], r["set"], r["probe"], r["tier"],
               r["exposures"], r["block"], r["family"])
        fam[key][0] += r["correct"]
        fam[key][1] += r["n"]
        fam[key][2].add(r["unit"])
    fcols = ["scale", "source", "optimizer", "set", "probe", "tier", "exposures", "block",
             "family", "correct", "n", "units"]
    with open(OUT / "igsm_table1_family.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fcols)
        for key in sorted(fam):
            k, n, us = fam[key]
            w.writerow(list(key) + [k, n, len(us)])

    # --- the check that matters: does this reproduce the published Table 1 iGSM cells?
    pub = json.loads(TIERS.read_text())
    by = collections.defaultdict(list)
    for r in kept:
        by[(r["scale"], r["source"], r["probe"], r["optimizer"], r["tier"], r["block"])].append(
            r["correct"] / r["n"])
    bad = checked = 0
    for key, item in sorted(pub.items()):
        scale, src, probe, opt = key.split("/")
        mine = []
        for lv in range(4):
            blocks = [v for (s, sr, p, o, l, b), v in by.items()
                      if (s, sr, p, o, l) == (scale, src, probe, opt, lv)]
            if not blocks:
                mine = None
                break
            mine.append(100 * sum(sum(v) / len(v) for v in blocks) / len(blocks))
        if mine is None:
            print("no rows for", key)
            continue
        checked += 1
        d = max(abs(a - b) for a, b in zip(mine, item["tiers"]))
        if d > 1e-6:
            bad += 1
            print("MISMATCH %-20s max|d|=%.6f" % (key, d))
    print("rows kept: %d (unit) -> %d (family); dropped the unused 130M set: %d rows"
          % (len(kept), len(fam), sum(dropped.values())))
    print("published Table 1 iGSM cells reproduced: %d of %d, mismatching %d" % (checked - bad, checked, bad))
    if bad:
        raise SystemExit("REFUSING: the reshaped data does not reproduce Table 1")
    print("estimator checked: per block the mean over units of a tier, then the mean over blocks")


if __name__ == "__main__":
    main()
