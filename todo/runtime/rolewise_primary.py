"""The registered primary reading of the role-wise iGSM 130M campaign.

Reported in the order fixed in advance (AMENDMENT_ROLEWISE_20261202.md, and the collaborator's
message of 2026-12-02), not in the order the numbers happen to favour:

  0. PER SOURCE. The campaign is 6 blocks PER SOURCE: the AdamW-source and Muon-source cells
     start from different base models at different learning rates (A: AdamW 1e-4 / Muon 1e-3;
     M: AdamW 3e-5 / Muon 3e-4), so they are read separately and never pooled into one block.
     The request was explicitly for both starting points.
  1. PRIMARY   the interaction  D(Muon) - D(AdamW)  with its 95% interval
  2. alongside it, EACH optimizer's own D
  3. over the 10 full-contrast families (primary) and the 7 original-rule families (secondary,
     registered in advance); both are reported, neither is chosen after the fact
  4. two-way cluster bootstrap over families and blocks, 2000 draws, seed 20261121
  5. an interval covering zero IS the result and is written as such

where, per optimizer, within a single checkpoint:

  D = G2_trained_pairs - G2_heldout_pairs        (percentage points)

D is paired inside one checkpoint, so the ~10-point run-to-run iGSM scatter largely cancels.
D(Muon) - D(AdamW) does cross checkpoints and puts part of it back; that is why the interval, not
the point estimate, is the reading.

The family subsets are taken from the registered plan's own `supports_full_contrast` and
`in_original_rule_subset` flags, never from a list written here, so this script cannot quietly
disagree with the registration about which families it reads.

THE REGISTERED ESTIMATOR IS CONSERVATIVE, AND THAT SHAPES HOW A COVERED INTERVAL READS.
The registered bootstrap resamples families and blocks independently and averages over the cross
product, so cell (f, b) carries weight w_f * w_b. For a quantity whose family and block effects
cancel, that double-counts the remaining cell noise. The interaction is exactly such a quantity:
D is differenced within one checkpoint, so family and block levels cancel out of
D(Muon) - D(AdamW) and only cell noise is left.

Measured in simulation over 500 synthetic campaigns at this campaign's shape (10 families x 6
blocks, true gap zero, per-panel scatter 8 points):

    true sampling SE                1.44 pts     (true 95% half-width 2.82)
    mean bootstrap 95% half-width   4.53 pts     1.61x too wide
    coverage of the true value      99.2%        (nominal 95%)
    false-positive rate              0.8%        (nominal 5%)

So the interval will not manufacture an effect -- the error is in the safe direction -- but it is
a blunt instrument for ruling one out. Simulated power at that shape is roughly 18% at a 3-point
gap, 56% at 5 and 98% at 8.

The estimator is NOT changed here: it is the registered one, it matches rolewise_dose_response.py,
and swapping it after seeing data is the thing the registration exists to prevent. Instead the
reading carries its own sensitivity (see `detectable`), derived from the bootstrap width actually
obtained, so whatever conservatism the real variance structure produces is already inside the
number reported. The conservatism is weaker for each optimizer's own D, where family and block
effects are real and resampling them is appropriate; it bites hardest on the interaction, which is
the primary reading.

Usage: python -I rolewise_primary.py <campaign report dir> [--out result.json]
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

SEED = 20261121
DRAWS = 2000
PANELS = ("G2_trained_pairs", "G2_heldout_pairs")
OPTIMIZERS = ("muon", "adamw")


def find_plan(report, camp):
    """family_surface_plan.json, whether read in place or from a packaged copy.

    camp["data_root"] is absolute on the host that ran the campaign. Results are routinely zipped
    and analysed elsewhere, where that path does not exist, so look next to the report as well.
    Checked in order; the first that exists wins.
    """
    cands = [Path(camp["data_root"]) / "family_surface_plan.json",
             report / "family_surface_plan.json",
             report / "data" / "family_surface_plan.json",
             report.parent / "family_surface_plan.json"]
    for c in cands:
        if c.is_file():
            return c
    raise SystemExit("family_surface_plan.json not found. Looked in:\n  %s\nIf this is a packaged "
                     "result, copy the plan next to the report directory."
                     % "\n  ".join(str(c) for c in cands))


def load(report):
    """-> counts[(source, family, block, optimizer, panel)] = [correct, n], plan, blocks per source.

    The source is part of the key. Without it the A-source and M-source cells of one rotation and
    order seed collapse into the same block and their counts are summed -- silently merging two
    different base models, trained at different learning rates, into a single "block", and
    discarding the per-starting-point reading the design asks for.
    """
    report = Path(report)
    camp = json.loads((report / "CAMPAIGN.json").read_text(encoding="utf-8"))
    cell_of = {c["id"]: c for c in camp["cells"]}
    counts = collections.defaultdict(lambda: [0, 0])
    blocks = collections.defaultdict(set)
    seen_cells, incomplete = set(), []
    for c in camp["cells"]:
        done = report / "evaluations" / c["id"] / "step0682" / "COMPLETE.json"
        if not done.exists():
            incomplete.append(c["id"])
            continue
        d = json.loads(done.read_text(encoding="utf-8"))
        if d.get("status") != "pass":
            incomplete.append(c["id"])
            continue
        block = "k%d-o%d" % (c["rotation"], c["order_seed"] % 100)
        source = c["source"]
        blocks[source].add(block)
        seen_cells.add(c["id"])
        for unit, v in (d["summaries"]["G2"].get("unit") or {}).items():
            fam, _, panel = unit.partition("/")
            if panel not in PANELS:
                continue
            acc = counts[(source, fam, block, c["optimizer"], panel)]
            acc[0] += int(round(v["official"] * v["n"]))
            acc[1] += v["n"]
    plan = json.loads(find_plan(report, camp).read_text(encoding="utf-8"))
    return (dict(counts), plan, {k: sorted(v) for k, v in blocks.items()},
            sorted(incomplete), camp, sorted(seen_cells))


def d_per_family_block(counts, source, fams, blocks):
    """D in points, per (family, block, optimizer) within ONE source. None if a panel is missing."""
    out = {}
    for fam in fams:
        for b in blocks:
            for o in OPTIMIZERS:
                got = [counts.get((source, fam, b, o, p)) for p in PANELS]
                if not all(g and g[1] for g in got):
                    out[fam, b, o] = None
                    continue
                tr, he = (100.0 * g[0] / g[1] for g in got)
                out[fam, b, o] = tr - he
    return out


def estimate(dvals, fams, blocks):
    """Mean over (family, block) of D per optimizer, and of the interaction."""
    per_opt, inter = {}, []
    for o in OPTIMIZERS:
        xs = [dvals[f, b, o] for f in fams for b in blocks if dvals.get((f, b, o)) is not None]
        per_opt[o] = float(np.mean(xs)) if xs else float("nan")
    for f in fams:
        for b in blocks:
            m, a = dvals.get((f, b, "muon")), dvals.get((f, b, "adamw"))
            if m is not None and a is not None:
                inter.append(m - a)
    return per_opt, (float(np.mean(inter)) if inter else float("nan")), len(inter)


def bootstrap(dvals, fams, blocks, rng):
    """Two-way cluster bootstrap over families and blocks, as registered."""
    draws = {"muon": [], "adamw": [], "interaction": []}
    nf, nb = len(fams), len(blocks)
    for _ in range(DRAWS):
        fi = rng.choice(nf, nf)
        bi = rng.choice(nb, nb)
        ff = [fams[i] for i in fi]
        bb = [blocks[i] for i in bi]
        po, it, n = estimate(dvals, ff, bb)
        if n:
            draws["muon"].append(po["muon"])
            draws["adamw"].append(po["adamw"])
            draws["interaction"].append(it)
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (float("nan"),) * 2
            for k, v in draws.items()}


def detectable(ci):
    """Smallest true gap this campaign could have detected, from the registered estimator's own width.

    An interval covering zero only means "no effect detected", and that is worth very little unless
    the reader is also told what size of effect WOULD have been detected. So the reading carries its
    own sensitivity, computed from the bootstrap width actually obtained rather than from a power
    calculation done in advance on assumed scatter:

        SE  ~ (hi - lo) / (2 * 1.96)
        MDE ~ (1.96 + 0.84) * SE        two-sided 5%, 80% power

    This is a normal approximation to the bootstrap distribution. It is a guide to sensitivity, not
    a second test, and it is reported as such.
    """
    lo, hi = ci
    if np.isnan(lo) or np.isnan(hi):
        return float("nan"), float("nan")
    se = (hi - lo) / (2 * 1.959964)
    return se, (1.959964 + 0.841621) * se


def verdict(est, ci):
    if np.isnan(est) or np.isnan(ci[0]):
        return "not estimable"
    if ci[0] > 0:
        return "interval excludes zero, positive"
    if ci[1] < 0:
        return "interval excludes zero, negative"
    return "interval covers zero"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    counts, plan, blocks, incomplete, camp, cells = load(args.report)
    pf = plan["families"]
    primary = sorted(f for f, v in pf.items() if v.get("supports_full_contrast"))
    secondary = sorted(f for f, v in pf.items() if v.get("in_original_rule_subset")
                       and v.get("supports_full_contrast"))
    sources = sorted(blocks)

    print("Role-wise iGSM 130M -- registered primary reading")
    print("campaign : %s" % args.report)
    print("cells    : %d of %d complete at step 682%s"
          % (len(cells), len(camp["cells"]),
             "" if not incomplete else "   INCOMPLETE: %s" % ", ".join(incomplete)))
    for src in sources:
        print("blocks   : source %s -- %d  (%s)" % (src, len(blocks[src]), ", ".join(blocks[src])))
    print("families : %d full-contrast (primary), %d original-rule (secondary)"
          % (len(primary), len(secondary)))
    print("estimator: D = G2_trained_pairs - G2_heldout_pairs, points; mean over (family, block);")
    print("           two-way cluster bootstrap over families and blocks, %d draws, seed %d"
          % (DRAWS, SEED))
    print("note     : the two sources are DIFFERENT base models at different learning rates")
    print("           (A: AdamW 1e-4 / Muon 1e-3; M: AdamW 3e-5 / Muon 3e-4), so they are read")
    print("           separately and never pooled into a single block.")
    if incomplete:
        print()
        print("WARNING: the campaign is not complete. The numbers below are a partial reading and")
        print("         are not the registered result.")

    out = {"campaign": str(args.report), "blocks": blocks, "draws": DRAWS, "seed": SEED,
           "cells_complete": len(cells), "cells_total": len(camp["cells"]),
           "incomplete_cells": incomplete, "sources": sources, "by_source": {}}

    for src in sources:
        bl = blocks[src]
        out["by_source"][src] = {"blocks": bl, "analyses": {}}
        for label, fams in (("PRIMARY: full-contrast families", primary),
                            ("SECONDARY (registered in advance): original-rule families",
                             secondary)):
            print()
            print("=" * 78)
            print("SOURCE %s -- %s" % (src, label))
            print("families: %s" % ", ".join(fams))
            if not fams:
                print("  none -- the plan records no family in this subset")
                continue
            dvals = d_per_family_block(counts, src, fams, bl)
            per_opt, inter, npairs = estimate(dvals, fams, bl)
            if not npairs:
                print("  no complete family x block pair for this source yet")
                continue
            ci = bootstrap(dvals, fams, bl, np.random.default_rng(SEED))

            # 1. the primary quantity first, as registered.
            print()
            print("  interaction  D(Muon) - D(AdamW) = %+6.2f pts   95%% CI [%+6.2f, %+6.2f]   %s"
                  % (inter, ci["interaction"][0], ci["interaction"][1],
                     verdict(inter, ci["interaction"])))
            # 2. then each optimizer's own D.
            print()
            for o in OPTIMIZERS:
                print("    D(%-5s) = %+6.2f pts   95%% CI [%+6.2f, %+6.2f]   %s"
                      % (o, per_opt[o], ci[o][0], ci[o][1], verdict(per_opt[o], ci[o])))
            print()
            print("    (%d family x block pairs contribute to the interaction)" % npairs)

            # Sensitivity, printed WITH the result rather than left to the reader to wonder about.
            se, mde = detectable(ci["interaction"])
            print()
            print("    sensitivity: SE ~ %.2f pts; this source could detect a gap of about"
                  " %.1f pts" % (se, mde))
            print("                 at 80% power. A covered interval means no effect of that size")
            print("                 was found -- not that a smaller effect is absent.")

            out["by_source"][src]["analyses"][label.split(":")[0].strip().lower()] = {
                "families": fams, "n_pairs": npairs,
                "interaction": {"estimate": inter, "ci95": list(ci["interaction"]),
                                "verdict": verdict(inter, ci["interaction"])},
                "per_optimizer": {o: {"estimate": per_opt[o], "ci95": list(ci[o]),
                                      "verdict": verdict(per_opt[o], ci[o])} for o in OPTIMIZERS},
                "sensitivity": {"se_points": se, "mde80_points": mde,
                                "note": ("minimum gap detectable at two-sided 5% and 80% power, "
                                         "from the bootstrap width; a guide, not a test")}}

    print()
    print("=" * 78)
    print("Both sources are reported, and both family subsets within each; none was chosen after")
    print("seeing the numbers. An interval covering zero is the result and is reported as such.")
    print("Section 3.2's wording follows the outcome, per the two forms agreed in advance.")
    print("The sources are NOT pooled: they are different base models at different learning rates,")
    print("and a single pooled number would not be the quantity the design registers.")

    if args.out:
        args.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print()
        print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
