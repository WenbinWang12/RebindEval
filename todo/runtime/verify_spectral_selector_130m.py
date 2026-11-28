"""Known-answer test for the spectral learning-rate selector, against the 130M E4CLR grid.

H100X's Q04 asks for a reproduction test of the selector and correctly refuses to treat the
selected rates alone as one: `lr_selection.json` records only `{tested: [...], selected: x}`, so
with it a selector can be replayed but not validated. The grid it chose from is the E4CLR panel-S
campaign, whose decision record carries the per-rate measurements.

This script applies the rule **as written in `DESIGN_E4F.json`** to those measurements and checks
that it lands on the four rates the project actually used:

    A  spectral_p05 = 1e-3    A  spectral_p1 = 3e-4
    M  spectral_p05 = 3e-4    M  spectral_p1 = 1e-4

The rule (DESIGN_E4F.json, `spectral.p05_and_p1`), for the part a decision record can test:

    score     = mean of the namex and bothx unit-macro accuracy on panel S at step 682
    eligible  = final G1 family-macro accuracy >= 90%
    pick      = the eligible point of the highest score; ties go to the smaller learning rate

The grid construction and the end-of-grid extension rule are not tested here: the decision record
holds the points that were run, not the reason each was added. Note the grids are five points wide
where the base grid is four (selected Muon rate x {1/10, 1/3, 1, 3}), so an extension did happen in
each case, and the tested span brackets every chosen rate on both sides -- which is the property
the extension rule exists to guarantee.

A PASS here does not prove the selector implementation is correct for iGSM at larger scales. It
proves the rule, applied to real measurements, reproduces the four known answers. Run it before
registering any iGSM spectral grid, as `todo/03_igsm_spectral_selector.md` requires.

Usage:  py -I verify_spectral_selector_130m.py <path to E4CLR_DECISION.md>
Exit:   0 if all four reproduce, 1 otherwise.
"""
import sys

KNOWN = {
    "A/spectral_p05": 1e-3,
    "A/spectral_p1": 3e-4,
    "M/spectral_p05": 3e-4,
    "M/spectral_p1": 1e-4,
}
G1_GATE = 90.0


def parse(path):
    """Rows of (case, lr, namex, bothx, score, g1, note) from the markdown decision table."""
    rows = []
    for line in open(path, encoding="utf-8"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 6 or cells[0] in ("case",) or cells[0].startswith("---"):
            continue
        try:
            rows.append((cells[0], float(cells[1]), float(cells[2]), float(cells[3]),
                         float(cells[4]), float(cells[5]),
                         cells[6] if len(cells) > 6 else ""))
        except ValueError:
            continue
    return rows


def pick(points):
    """The rule: among points whose G1 clears the gate, the highest score, ties to the smaller lr."""
    eligible = [p for p in points if p[5] >= G1_GATE]
    if not eligible:
        return None
    best = max(p[4] for p in eligible)
    return min((p for p in eligible if p[4] == best), key=lambda p: p[1])


def main(path):
    rows = parse(path)
    if not rows:
        sys.exit(f"no grid points parsed from {path}")
    print(f"{len(rows)} grid points from {path}\n")

    ok = True
    for case in sorted({r[0] for r in rows}):
        points = [r for r in rows if r[0] == case]
        # the record's own score column must be the mean of namex and bothx, or the rule is being
        # applied to a different quantity than the one it names
        inconsistent = [r for r in points if abs((r[2] + r[3]) / 2 - r[4]) > 0.06]
        chosen = pick(points)
        marked = [r[1] for r in points if "best" in r[6]]
        expected = KNOWN.get(case)

        good = (chosen is not None and expected is not None
                and abs(chosen[1] - expected) < 1e-12
                and marked == [expected] and not inconsistent)
        ok &= good
        print(f"  {case:18s} tested {[r[1] for r in points]}")
        print(f"  {'':18s} eligible (G1>={G1_GATE:.0f}) {[r[1] for r in points if r[5] >= G1_GATE]}")
        print(f"  {'':18s} rule picks {chosen[1] if chosen else None}, project used {expected}, "
              f"record marks {marked}")
        if inconsistent:
            print(f"  {'':18s} SCORE COLUMN IS NOT mean(namex, bothx) at "
                  f"{[r[1] for r in inconsistent]}")
        print(f"  {'':18s} -> {'PASS' if good else 'FAIL'}\n")

    print("ALL FOUR REPRODUCE" if ok else "DOES NOT REPRODUCE -- do not register any spectral grid")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
