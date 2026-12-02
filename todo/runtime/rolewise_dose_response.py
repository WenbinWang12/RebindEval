"""Does the role-wise iGSM deficit grow with the share of unseen role-name pairs?

Registered in advance in AMENDMENT_ROLEWISE_20261202.md under "Dilution": the compiler carries
`moved_fraction` on every Rebind row, 1.00 in the twelve unrelaxed families and 0.50 to 0.75 in the
four relaxed ones, so the contrast can be read against the dose without a new run.

  D(family)  = G2_trained_pairs - G2_heldout_pairs, per optimizer, per block
  contrast   = D(Muon) - D(AdamW)
  dose       = moved_fraction of that family (0.50, 0.75 or 1.00)

Reports the contrast per dose level and the slope against the dose, with a two-way cluster bootstrap
over families and blocks (2000 draws, seed 20261121, as registered).

HONEST LIMIT, printed with the result: the dose is confounded with family identity -- one family at
0.50, three at 0.75, twelve at 1.00 -- so this is suggestive, not a controlled dose-response. The
controlled version is the VarTrace partial-move variant, which needs new data.

Usage: python -I rolewise_dose_response.py <campaign report dir> [--out json]
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

SEED = 20261121
DRAWS = 2000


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
    """(source, family, block, optimizer, probe_unit) -> [correct, n] at the final step.

    The source belongs in the key: the A-source and M-source cells of one rotation and order seed
    are different base models at different learning rates, and without the source they collapse
    into one block and their counts are summed.
    """
    acc = collections.defaultdict(lambda: [0, 0])
    doses, blocks = {}, {}
    camp = json.loads((report / "CAMPAIGN.json").read_text())
    cell_of = {c["id"]: c for c in camp["cells"]}
    for d in sorted((report / "evaluations").iterdir()):
        done = d / "step0682" / "COMPLETE.json"
        if not done.exists():
            continue
        cell = cell_of.get(d.name)
        if cell is None:
            continue
        block = "k%d-o%d" % (cell["rotation"], cell["order_seed"] % 100)
        blocks.setdefault(cell["source"], set()).add(block)
        summ = json.loads(done.read_text())["summaries"]["G2"]
        for unit, v in summ.get("unit", {}).items():
            fam, _, panel = unit.partition("/")
            if panel not in ("G2_trained_pairs", "G2_heldout_pairs"):
                continue
            k = acc[(cell["source"], fam, block, cell["optimizer"], panel)]
            k[0] += int(round(v["official"] * v["n"]))
            k[1] += v["n"]
    plan = json.loads(find_plan(report, camp).read_text(encoding="utf-8"))
    for fam, fp in plan["families"].items():
        # Select on `supports_full_contrast`, not on `feasible`.
        #
        # `feasible` is written by rolewise_build_plan.py into rolewise_name_plan.json and is NOT
        # among the fields rolewise_compile.py copies into family_surface_plan.json, which is the
        # file opened here. Asking for it returned None for every family, so `doses` came back
        # empty and this script printed its header and no rows -- a silent empty report rather than
        # an error. Fixed 2026-12-03, before the campaign was read.
        #
        # `supports_full_contrast` is the right condition anyway: the dose is read off
        # D = G2_trained_pairs - G2_heldout_pairs, which is only defined where the family supports
        # the full contrast. It is also the set the registration describes -- the rescued families
        # at doses 0.75, 0.50, 0.75 are q0_f1, q0_f2 and q2_f2; q3_f2 is relaxed but has no full
        # contrast and so carries no D to put against its dose.
        if fp.get("supports_full_contrast"):
            doses[fam] = fp["moved_fraction"]
    if not doses:
        raise SystemExit(
            "no family in the plan has supports_full_contrast -- refusing to report an empty "
            "dose-response")
    return dict(acc), doses, {k: sorted(v) for k, v in blocks.items()}


def contrast(acc, source, fams, blocks):
    """Mean over (family, block) of [D(muon) - D(adamw)] in points, within ONE source."""
    vals = []
    for f in fams:
        for b in blocks:
            d = {}
            for opt in ("adamw", "muon"):
                parts = {}
                for panel in ("G2_trained_pairs", "G2_heldout_pairs"):
                    kn = acc.get((source, f, b, opt, panel))
                    if kn is None or kn[1] == 0:
                        break
                    parts[panel] = 100.0 * kn[0] / kn[1]
                if len(parts) != 2:
                    break
                d[opt] = parts["G2_trained_pairs"] - parts["G2_heldout_pairs"]
            if len(d) == 2:
                vals.append(d["muon"] - d["adamw"])
    return float(np.mean(vals)) if vals else None


def boot(acc, fams, blocks, stat):
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(DRAWS):
        ff = [fams[i] for i in rng.integers(0, len(fams), len(fams))]
        bb = [blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]
        v = stat(ff, bb)
        if v is not None and not np.isnan(v):
            out.append(v)
    if not out:
        return [float("nan")] * 2
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def boot_src(acc, source, fams, blocks, stat):
    """Two-way cluster bootstrap over families and blocks, within one source."""
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(DRAWS):
        ff = [fams[i] for i in rng.integers(0, len(fams), len(fams))]
        bb = [blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]
        v = stat(source, ff, bb)
        if v is not None and not np.isnan(v):
            out.append(v)
    if not out:
        return [float("nan")] * 2
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    acc, doses, blocks = load(a.report)
    if not acc:
        raise SystemExit("no completed step0682 evaluations yet")
    sources = sorted(blocks)
    fams = sorted({k[1] for k in acc} & set(doses))
    by_dose = collections.defaultdict(list)
    for f in fams:
        by_dose[doses[f]].append(f)

    res = {"blocks": blocks, "sources": sources, "families": len(fams), "by_source": {}}
    print("contrast D(Muon) - D(AdamW) on role-wise iGSM, by share of unseen pairs")
    print("The two sources are different base models at different learning rates, so they are")
    print("reported separately and never pooled.")

    def slope(source, ff, bb):
        xs, ys = [], []
        for f in ff:
            v = contrast(acc, source, [f], bb)
            if v is not None:
                xs.append(doses[f])
                ys.append(v)
        if len(set(xs)) < 2:
            return None
        return float(np.polyfit(xs, ys, 1)[0])

    for src in sources:
        bl = blocks[src]
        entry = {"blocks": bl, "by_dose": {}}
        print()
        print("=" * 72)
        print("SOURCE %s  (%d blocks)" % (src, len(bl)))
        print("%-7s %-9s %10s  %-20s" % ("dose", "families", "contrast", "95% interval"))
        for dose in sorted(by_dose):
            ff = sorted(by_dose[dose])
            est = contrast(acc, src, ff, bl)
            if est is None:
                continue
            lo, hi = boot_src(acc, src, ff, bl, lambda s_, f, b: contrast(acc, s_, f, b))
            entry["by_dose"]["%.2f" % dose] = {"contrast": est, "ci95": [lo, hi],
                                               "families": ff, "n_families": len(ff)}
            print("%-7.2f %-9d %10.2f  [%7.2f, %7.2f]" % (dose, len(ff), est, lo, hi))

        sl = slope(src, fams, bl)
        if sl is not None:
            lo, hi = boot_src(acc, src, fams, bl, slope)
            entry["slope_per_unit_dose"] = {"estimate": sl, "ci95": [lo, hi]}
            print()
            print("slope against dose: %+.2f points per unit share  [%+.2f, %+.2f]" % (sl, lo, hi))
            print("(negative = the deficit grows as more of the problem's pairs are unseen)")
        res["by_source"][src] = entry

    print()
    print("LIMIT: the dose is confounded with family identity (%s), so this is suggestive, not a"
          % ", ".join("%.2f:%d" % (d, len(f)) for d, f in sorted(by_dose.items())))
    print("controlled dose-response. The controlled test is the VarTrace partial-move variant.")
    print("Appendix only; at most one sentence in the main text noting the direction agrees.")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print("wrote", a.out)


if __name__ == "__main__":
    main()
