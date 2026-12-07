"""Panel levels and the registered floor rule for one role-wise iGSM campaign (written 2026-12-07).

Run AFTER the registered reading (rolewise_primary.py, rolewise_dose_response.py), never instead of it.
It adds the two things AMENDMENT_ROLEWISE_4SCALE_20261205.md registered beside the primary interval and
that the registered reader does not print:

  1. the floor rule: a primary family is FLOORED at a source if G2_heldout_pairs has zero correct at
     step 682 in every block for BOTH optimizers (symmetric in the optimizers). The number of floored
     families is reported; if more than half of the primary families are floored the estimand is not
     identified at that source.
  2. the tertiary contrast: the primary contrast over the primary families that are not floored,
     computed only if at least three remain. Never in place of the primary.

and the panel levels the paper's table shows (Train, Seen, Rebind with trained pairs, Rebind with
withheld pairs), with the weighting of the registered reader: the mean over (family, block) of the
per-unit accuracy, over the primary families.

Nothing is re-derived: load(), d_per_family_block(), estimate(), bootstrap(), verdict() and the seed
are imported from the registered rolewise_primary.py given by --primary, whose sha256 is written
into the output. Read-only on the campaign; writes only --out.

Usage: python -I rolewise_levels_floor.py --primary <rolewise_primary.py> <campaign report dir> --out levels.json
"""
import argparse
import collections
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

LEVEL_PANELS = (("M", "m"), ("G1", "G1"), ("G2", "G2_trained_pairs"), ("G2", "G2_heldout_pairs"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report", type=Path)
    ap.add_argument("--primary", type=Path, required=True, help="the registered rolewise_primary.py")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    assert not args.out.exists(), "refusing to overwrite %s" % args.out

    spec = importlib.util.spec_from_file_location("rolewise_primary_registered", args.primary)
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)

    counts, plan, blocks, incomplete, camp, cells = rp.load(args.report)
    assert not incomplete, "campaign not complete: %s" % incomplete
    pf = plan["families"]
    primary = sorted(f for f, v in pf.items() if v.get("supports_full_contrast"))

    # Train and Seen levels come from the same step-682 receipts the registered reader opens.
    unit_acc = collections.defaultdict(dict)   # (source, optimizer, name) -> {(family, block): accuracy %}
    for c in camp["cells"]:
        d = json.loads((args.report / "evaluations" / c["id"] / "step0682" / "COMPLETE.json").read_text(encoding="utf-8"))
        assert d.get("status") == "pass", c["id"]
        block = "k%d-o%d" % (c["rotation"], c["order_seed"] % 100)
        for probe, panel in LEVEL_PANELS:
            for unit, v in (d["summaries"][probe].get("unit") or {}).items():
                fam, _, name = unit.partition("/")
                if name == panel and fam in primary:
                    unit_acc[(c["source"], c["optimizer"], panel)][(fam, block)] = 100.0 * v["official"]

    out = {"campaign": str(args.report), "campaign_sha256": hashlib.sha256((args.report / "CAMPAIGN.json").read_bytes()).hexdigest(),
           "registered_reader_sha256": hashlib.sha256(args.primary.read_bytes()).hexdigest(),
           "cells_complete": len(cells), "cells_total": len(camp["cells"]), "primary_families": primary,
           "floor_rule": ("G2_heldout_pairs has zero correct at step 682 in every block for both optimizers "
                          "(AMENDMENT_ROLEWISE_4SCALE_20261205.md)")}

    for src in sorted(blocks):
        bl = blocks[src]
        print("=" * 78)
        print("SOURCE %s   blocks %s" % (src, ", ".join(bl)))
        for o in ("adamw", "muon"):
            for _, panel in LEVEL_PANELS:
                xs = unit_acc[(src, o, panel)]
                assert len(xs) == len(primary) * len(bl), (src, o, panel, len(xs))
                key = "M" if panel == "m" else panel
                out["%s/full10/%s/%s" % (src, o, key)] = [round(float(np.mean(list(xs.values()))), 4), len(xs)]
            print("  %-5s  Train %5.1f  Seen %5.1f  Rebind trained pairs %5.1f  withheld pairs %5.1f" % tuple(
                [o] + [out["%s/full10/%s/%s" % (src, o, k)][0] for k in ("M", "G1", "G2_trained_pairs", "G2_heldout_pairs")]))

        # the registered floor rule, from the registered reader's own counts
        per_family, floored = {}, []
        for fam in primary:
            row = {}
            for o in rp.OPTIMIZERS:
                for panel in rp.PANELS:
                    got = [counts[(src, fam, b, o, panel)] for b in bl]
                    row["%s/%s" % (o, panel)] = [sum(g[0] for g in got), sum(g[1] for g in got)]
            zero = all(counts[(src, fam, b, o, "G2_heldout_pairs")][0] == 0 for b in bl for o in rp.OPTIMIZERS)
            row["floored"] = zero
            per_family[fam] = row
            if zero:
                floored.append(fam)
        kept = [f for f in primary if f not in floored]
        identified = len(floored) * 2 <= len(primary)
        out["%s/floor_families" % src] = floored
        out["%s/per_family_counts" % src] = per_family
        out["%s/identified_by_floor_rule" % src] = identified
        print("  floored families: %d of %d (%s) -> estimand %s" % (
            len(floored), len(primary), ", ".join(floored) or "none",
            "identified" if identified else "NOT identified (more than half floored)"))
        for fam in primary:
            r = per_family[fam]
            print("    %-8s withheld adamw %3d/%-3d muon %3d/%-3d | trained adamw %3d/%-3d muon %3d/%-3d%s" % (
                fam, r["adamw/G2_heldout_pairs"][0], r["adamw/G2_heldout_pairs"][1],
                r["muon/G2_heldout_pairs"][0], r["muon/G2_heldout_pairs"][1],
                r["adamw/G2_trained_pairs"][0], r["adamw/G2_trained_pairs"][1],
                r["muon/G2_trained_pairs"][0], r["muon/G2_trained_pairs"][1], "   FLOORED" if r["floored"] else ""))

        # tertiary: the same contrast over the primary families off the floor, only if at least three remain
        if len(kept) >= 3 and len(kept) < len(primary):
            dvals = rp.d_per_family_block(counts, src, kept, bl)
            per_opt, inter, npairs = rp.estimate(dvals, kept, bl)
            ci = rp.bootstrap(dvals, kept, bl, np.random.default_rng(rp.SEED))
            out["%s/tertiary" % src] = {
                "families": kept, "n_pairs": npairs,
                "interaction": {"estimate": inter, "ci95": list(ci["interaction"]), "verdict": rp.verdict(inter, ci["interaction"])},
                "per_optimizer": {o: {"estimate": per_opt[o], "ci95": list(ci[o])} for o in rp.OPTIMIZERS}}
            print("  tertiary (%d families off the floor): interaction %+.2f [%+.2f, %+.2f]  %s" % (
                len(kept), inter, ci["interaction"][0], ci["interaction"][1], rp.verdict(inter, ci["interaction"])))
            print("     D(muon) %+.2f  D(adamw) %+.2f" % (per_opt["muon"], per_opt["adamw"]))
        elif len(kept) == len(primary):
            out["%s/tertiary" % src] = {"status": "no family floored; the tertiary contrast is the primary"}
            print("  tertiary: no family floored, so it is the primary contrast")
        else:
            out["%s/tertiary" % src] = {"status": "fewer than three families off the floor; not computed"}
            print("  tertiary: fewer than three families off the floor; not computed")

    args.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
