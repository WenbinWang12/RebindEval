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

A PASS checks both the rule above and the existing selector's decide() implementation against
all 20 measured grid points. No campaign or per-family G1 evidence is synthesized from this
aggregate table. Campaign loading, G1 aggregation, original grid construction/extension history,
and larger-scale execution remain outside this check. The record has rounded percentages; this
checks the recorded values rather than reconstructing their unavailable item-level precision.

Usage:  py -I -B verify_spectral_selector_130m.py <path to E4CLR_DECISION.md> [--output result.json]
Exit:   0 if all four reproduce, 1 otherwise.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys

KNOWN = {
    "A/spectral_p05": 1e-3,
    "A/spectral_p1": 3e-4,
    "M/spectral_p05": 3e-4,
    "M/spectral_p1": 1e-4,
}
G1_GATE = 90.0
DEFAULT_SELECTOR = Path(__file__).with_name("e4f_select_spectral_lr.py")
DEFAULT_NEIGHBOUR = Path(__file__).resolve().parents[2] / "tools/e4f_code/igsm/select_lr_scale.py"


def parse(path):
    """Rows of (case, lr, namex, bothx, score, g1, note) from the markdown decision table."""
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] in ("case",) or cells[0].startswith("---"):
            continue
        if len(cells) > 1 and cells[1].startswith("->"):
            continue
        if len(cells) < 6:
            if cells[0] in KNOWN:
                raise ValueError(f"incomplete grid row at line {number}")
            continue
        try:
            rows.append((cells[0], float(cells[1]), float(cells[2]), float(cells[3]),
                         float(cells[4]), float(cells[5]),
                         cells[6] if len(cells) > 6 else ""))
        except ValueError as exc:
            if cells[0] in KNOWN:
                raise ValueError(f"invalid numeric grid row at line {number}") from exc
    return rows


def validate(rows):
    cases = {r[0] for r in rows}
    if cases != set(KNOWN):
        raise ValueError(f"expected exactly four cases; missing={sorted(set(KNOWN) - cases)}, "
                         f"unexpected={sorted(cases - set(KNOWN))}")
    if len(rows) != 20:
        raise ValueError(f"expected 20 grid points, found {len(rows)}")
    for case in KNOWN:
        points = [r for r in rows if r[0] == case]
        if len(points) != 5:
            raise ValueError(f"expected five grid points for {case}, found {len(points)}")
        if any(not all(math.isfinite(v) for v in r[1:6]) for r in points):
            raise ValueError(f"nonfinite grid value for {case}")
        if any(r[1] <= 0 or any(not 0 <= v <= 100 for v in r[2:6]) for r in points):
            raise ValueError(f"invalid rate or percentage for {case}")
        if len({r[1] for r in points}) != len(points):
            raise ValueError(f"duplicate grid rate for {case}")
        # The source table rounds columns to one decimal place.
        if any(abs((r[2] + r[3]) / 2 - r[4]) > 0.06 for r in points):
            raise ValueError(f"score column is not mean(namex, bothx) for {case}")


def pick(points):
    """The rule: among points whose G1 clears the gate, the highest score, ties to the smaller lr."""
    eligible = [p for p in points if p[5] >= G1_GATE]
    if not eligible:
        return None
    best = max(p[4] for p in eligible)
    return min((p for p in eligible if p[4] == best), key=lambda p: p[1])


def evidence(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reproduce(path, selector=DEFAULT_SELECTOR, neighbour_module=DEFAULT_NEIGHBOUR):
    result = {
        "schema": "igsm-e4clr-130m-selector-reproduction-v1", "status": "FAIL",
        "task": "igsm", "size": "130m", "experiment": "E4CLR",
        "target_reuse_experiment": "E4S",
        "mode": "cpu_known_answer", "gpu_attempts": 0,
        "expected_lrs": dict(KNOWN), "reproduced_lrs": {}, "rule_lrs": {},
        "mismatches": [], "cases": {},
        "limitations": ["Rounded aggregate measurements, not raw item or family results",
                        "Campaign loading and G1 family aggregation not tested",
                        "Original grid construction and extension history not tested",
                        "No larger-scale registration, GPU execution or acceptance"],
    }
    try:
        result.update(input=evidence(path), selector=evidence(selector),
                      neighbour_module=evidence(neighbour_module), adapter=evidence(__file__))
        result["selector_sha256"] = result["selector"]["sha256"]
        rows = parse(path)
        result["grid_points"] = len(rows)
        validate(rows)
        implementation = load_module(selector, "historical_e4f_selector")
        base = load_module(neighbour_module, "historical_igsm_neighbour")
        for case in sorted(KNOWN):
            points = sorted((r for r in rows if r[0] == case), key=lambda r: r[1])
            chosen = pick(points)
            rule_lr = chosen[1] if chosen else None
            marked = [r[1] for r in points if re.search(r"\bbest\b", r[6])]
            measured = [{"lr": r[1], "namex": r[2], "bothx": r[3],
                         "score": r[4], "g1": r[5]} for r in points]
            # All known winners must be interior. No extension history is inferred;
            # the rounds_used argument cannot affect a decision with no grid edge.
            decision = implementation.decide(measured, 0, 3, base.neighbour)
            selected = decision.get("best_lr")
            if (isinstance(selected, bool) or not isinstance(selected, (int, float))
                    or not math.isfinite(selected)):
                selected = None
            expected = KNOWN[case]
            good = (rule_lr == expected and marked == [expected] and selected == expected
                    and points[0][1] < expected < points[-1][1]
                    and decision.get("final") is True and decision.get("status") == "final"
                    and decision.get("edge") is None and decision.get("extend_lr") is None)
            result["rule_lrs"][case] = rule_lr
            result["reproduced_lrs"][case] = selected
            result["cases"][case] = {"points": measured, "marked_best": marked,
                                      "selector_status": str(decision.get("status")),
                                      "status": "PASS" if good else "FAIL"}
            if not good:
                result["mismatches"].append(case)
        if not result["mismatches"]:
            result["status"] = "PASS"
    except (OSError, ValueError, TypeError, KeyError, AttributeError, AssertionError) as exc:
        result["mismatches"].append(str(exc))
    return result


def main(path, *, selector=DEFAULT_SELECTOR, neighbour_module=DEFAULT_NEIGHBOUR, output=None):
    result = reproduce(path, selector, neighbour_module)
    print(f"{result.get('grid_points', 0)} grid points from {path}\n")
    for case, details in result["cases"].items():
        print(f"  {case:18s} rule picks {result['rule_lrs'][case]}, "
              f"selector picks {result['reproduced_lrs'][case]}, "
              f"project used {KNOWN[case]}, record marks {details['marked_best']} -> {details['status']}")
    for message in result["mismatches"]:
        print("  FAIL:", message)
    ok = result["status"] == "PASS"
    print("ALL FOUR REPRODUCE" if ok else "DOES NOT REPRODUCE -- do not register any spectral grid")
    if output is not None:
        Path(output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("--selector", type=Path, default=DEFAULT_SELECTOR)
    ap.add_argument("--neighbour-module", type=Path, default=DEFAULT_NEIGHBOUR)
    ap.add_argument("--output", type=Path, help="JSON result evidence, including input and code hashes")
    args = ap.parse_args()
    sys.exit(main(args.path, selector=args.selector, neighbour_module=args.neighbour_module, output=args.output))
