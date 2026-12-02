"""Where does the v3 coverage variant's Rebind accuracy sit in the 30-70% band?

Every RR-vartrace-v3 cell is already evaluated at ten steps (20, 30, 45, 70, 100, 150, 220, 320,
460, 682), so the variant's whole difficulty curve is on disk. If an earlier step puts Rebind inside
the band, the "harder variant" needs no new training at all: it is the same registered data, the
same frozen evaluator, read at a step fixed in advance.

BLINDING. The calibration rule is that the step may be chosen from the average Rebind accuracy over
the two optimizers, or from AdamW alone, but never from the Muon - AdamW gap: choosing by the gap
selects the variant on the effect it exists to measure. So this script reports exactly ONE of those
two readings, named by the required --read flag, and never both. Printing both would defeat the rule
by arithmetic -- with the mean m and AdamW a in hand, Muon is 2m - a and the gap is 2(m - a).

The flag is required rather than defaulted so that the registration has to name the reading before
the scan is run, and the choice is recorded in the output JSON.

Usage:
    python -I step_band_scan.py --read mean <campaign-dir> [<campaign-dir> ...] --out scan.json
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

LO, HI = 30.0, 70.0          # the pre-registered target band for Rebind accuracy
PROBE = "G2"                 # Rebind
DIAG = ("M", "G1")           # Train, Seen -- so "in band" cannot mean "has not learned"
CELL = re.compile(r"^rrvt3-(?P<scale>[^-]+)-w(?P<world>\d+)-(?P<regime>[a-z]+_[a-z]+)-"
                  r"(?P<source>[AM])-(?P<optim>adamw|muon)(?:-lr(?P<lr>[\w.\-+]+))?$")


def cell_accuracies(step_dir):
    """Item-weighted accuracy per probe of one cell at one step, in percent, or None."""
    f = step_dir / "COMPLETE.json"
    if not f.is_file():
        return None
    d = json.loads(f.read_text(encoding="utf-8"))
    if d.get("status") != "pass":
        return None
    out = {}
    for probe in (PROBE,) + DIAG:
        fam = (d.get("summaries") or {}).get(probe, {}).get("family")
        if not fam:
            continue
        den = sum(v["n"] for v in fam.values())
        if den:
            out[probe] = 100.0 * sum(v["official"] * v["n"] for v in fam.values()) / den
    return out if PROBE in out else None


def scan(campaigns):
    """(scale, source, step, regime, optim) -> [{probe: accuracy} over worlds]"""
    acc = defaultdict(list)
    for camp in campaigns:
        ev = Path(camp) / "evaluations"
        if not ev.is_dir():
            continue
        for cell in sorted(ev.iterdir()):
            m = CELL.match(cell.name)
            if not m:
                continue
            g = m.groupdict()
            for step_dir in sorted(cell.glob("step*")):
                a = cell_accuracies(step_dir)
                if a is None:
                    continue
                step = int(step_dir.name[4:])
                acc[(g["scale"], g["source"], step, g["regime"], g["optim"])].append(a)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("campaigns", nargs="+")
    ap.add_argument("--read", required=True, choices=("mean", "adamw"),
                    help="the ONE blind reading to report: 'mean' = average over both optimizers, "
                         "'adamw' = AdamW only. Never both; see the module docstring.")
    ap.add_argument("--regime", default=None, help="restrict to one regime, e.g. anchor_unc")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    acc = scan(args.campaigns)
    if not acc:
        raise SystemExit("no RR-vartrace-v3 cells found under the given campaign dirs")

    # Collapse optimizers FIRST, by the chosen reading, so no per-optimizer number survives.
    rows = {}
    for (scale, source, step, regime, optim), vals in acc.items():
        if args.regime and regime != args.regime:
            continue
        rows.setdefault((scale, source, step, regime), {})[optim] = vals

    def blind(by_optim, probe):
        """The ONE chosen reading of `probe`: AdamW only, or the average over both optimizers."""
        per = {}
        for optim, world_vals in by_optim.items():
            xs = [w[probe] for w in world_vals if probe in w]
            if xs:
                per[optim] = sum(xs) / len(xs)
        if args.read == "adamw":
            return per.get("adamw"), len(by_optim.get("adamw") or ())
        if len(per) != 2:
            return None, 0      # the mean is only blind if both optimizers are present
        return sum(per.values()) / 2.0, min(len(v) for v in by_optim.values())

    cells, table = {}, []
    for key in sorted(rows, key=lambda k: (k[0], k[1], k[3], k[2])):
        scale, source, step, regime = key
        reading, worlds = blind(rows[key], PROBE)
        if reading is None:
            continue
        diag = {pr: blind(rows[key], pr)[0] for pr in DIAG}
        cells["%s/%s/%s/step%d" % (scale, source, regime, step)] = dict(
            [("rebind_%s" % args.read, round(reading, 2)), ("worlds", worlds),
             ("in_band", LO <= reading <= HI)] +
            [("%s_%s" % (pr.lower(), args.read), (round(v, 2) if v is not None else None))
             for pr, v in diag.items()])
        table.append((scale, source, regime, step, reading, worlds, LO <= reading <= HI, diag))

    print("Rebind accuracy, %s reading only. Band %g-%g%%. Probe %s, item-weighted over 16 families."
          % ("optimizer-average" if args.read == "mean" else "AdamW-only", LO, HI, PROBE))
    print("%-6s %-3s %-11s %6s %9s %7s %7s %7s %s"
          % ("scale", "src", "regime", "step", "rebind%", "train%", "seen%", "worlds", ""))
    fmt = lambda v: ("%7.2f" % v) if v is not None else "      -"
    for scale, source, regime, step, r, w, ok, diag in table:
        print("%-6s %-3s %-11s %6d %9.2f %s %s %7d %s"
              % (scale, source, regime, step, r, fmt(diag.get("M")), fmt(diag.get("G1")), w,
                 "<- in band" if ok else ""))

    # The registered choice. All four regimes must be read at the SAME step -- reading each regime
    # at its own best step would vary the amount of training across the conditions being compared,
    # which is the confound the 2x2 exists to avoid. So: among steps where every regime present is
    # inside the band, take the one whose mean Rebind over regimes is closest to the band midpoint.
    mid = (LO + HI) / 2
    per_step = defaultdict(dict)
    for scale, source, regime, step, r, w, ok, diag in table:
        per_step[(scale, source)].setdefault(step, {})[regime] = (r, ok, diag)
    choice = {}
    for k, steps in sorted(per_step.items()):
        n_reg = max(len(v) for v in steps.values())
        ok_steps = [(st, v) for st, v in steps.items()
                    if len(v) == n_reg and all(o for _, o, _ in v.values())]
        if not ok_steps:
            continue
        st, v = min(ok_steps,
                    key=lambda sv: abs(sum(r for r, _, _ in sv[1].values()) / len(sv[1]) - mid))
        rs = [r for r, _, _ in v.values()]
        tr = [d.get("M") for _, _, d in v.values() if d.get("M") is not None]
        sn = [d.get("G1") for _, _, d in v.values() if d.get("G1") is not None]
        choice["%s/%s" % k] = {
            "step": st, "regimes": n_reg,
            "rebind_mean_over_regimes": round(sum(rs) / len(rs), 2),
            "rebind_min": round(min(rs), 2), "rebind_max": round(max(rs), 2),
            "train_mean": round(sum(tr) / len(tr), 2) if tr else None,
            "seen_mean": round(sum(sn) / len(sn), 2) if sn else None,
            "all_regimes_in_band": True,
            "candidate_steps": sorted(st2 for st2, _ in ok_steps)}

    print("")
    print("Registered step choice -- all regimes in band at one shared step, "
          "mean closest to %g%%:" % mid)
    print("%-6s %-3s %6s %9s %13s %7s %7s  %s"
          % ("scale", "src", "step", "rebind%", "range", "train%", "seen%", "other in-band steps"))
    if not choice:
        print("  none -- no single step puts every regime inside the band")
    for k, v in sorted(choice.items()):
        scale, source = k.split("/")
        print("%-6s %-3s %6d %9.2f  %5.1f-%5.1f %7s %7s  %s"
              % (scale, source, v["step"], v["rebind_mean_over_regimes"],
                 v["rebind_min"], v["rebind_max"],
                 ("%.1f" % v["train_mean"]) if v["train_mean"] is not None else "-",
                 ("%.1f" % v["seen_mean"]) if v["seen_mean"] is not None else "-",
                 ",".join(str(x) for x in v["candidate_steps"])))
    print("")
    print("Train%% is the sanity check: a step is a fair 'matched difficulty' reading only if the")
    print("model has actually learned the training distribution there. A low Train%% means the cell")
    print("is undertrained, not that the task is harder.")

    if args.out:
        args.out.write_text(json.dumps(
            {"reading": args.read, "band": [LO, HI], "probe": PROBE, "diagnostics": list(DIAG),
             "estimator": "item-weighted over families, then mean over worlds, "
                          "then the chosen optimizer reading",
             "selection_rule": "all regimes inside the band at one shared step; among those, the "
                               "step whose mean Rebind over regimes is closest to the band midpoint",
             "cells": cells, "registered_step_choice": choice},
            indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print("")
        print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
