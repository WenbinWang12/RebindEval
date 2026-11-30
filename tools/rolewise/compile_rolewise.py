"""Compile the role-wise iGSM data: the surface compiler plus the hold-out rule.

Step 1 of `DESIGN_ROLEWISE_4SCALE.json` `execution.steps_before_any_run`. Step 2 is
`audit_rolewise.py`, which re-derives the rule independently and must pass before anything is
trained on this data.

What this does and does not change
----------------------------------
Everything about the surface construction is the frozen v1/v3 machinery, used unchanged: the
families, parents, templates, numbers, premise orders, frequency levels, schedules, rotations,
order seeds, the within-parent design, and the probe parents of M and G1. The design says so in as
many words ("Templates, parents, numbers, premise orders, frequency levels ... are those of the
main iGSM data").

The one thing that changes is **which assignments are allowed to appear in training**, and the
addition of two test panels:

    train              assignments that share no role-name pair with H
    G2_trained_pairs   an admissible assignment that is not a training assignment and whose every
                       pair occurs in training (for the six families that have only one admissible
                       assignment, a training assignment is reused -- the design provides for this)
    G2_heldout_pairs   the assignment h itself, so every pair is held out

H comes from `rolewise_rule.py`, which hashes (family, layer, salt) and nothing else. The audit
re-derives it from the same module but reads only the compiled rows, so a compiler that builds the
wrong assignments is caught.

Candidate assignments
---------------------
The surface construction does not allow every permutation: `name_candidates` only permutes names
that are already familiar and respects the unique/non-unique grouping of each layer. So the
admissible set is the intersection of

    (a) what the surface construction yields for this family, and
    (b) what the hold-out rule permits

and (b) is applied as a filter over (a) rather than by enumerating permutations independently. A
family whose intersection is empty is reported and skipped, not silently dropped.

Usage
-----
  python3 compile_rolewise.py --plan <v1 family plan> --out <dir> [--families f1,f2] [--dry-run]

Without the frozen v1 tree this cannot run; `--self-test` exercises the assignment selection on
synthetic families so the logic can be checked off-host.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rolewise_rule import (held_out_assignment, held_out_pairs, is_admissible_for_training,
                           pairs_of)

MAX_TRAIN_ASSIGNMENTS = 8          # the design's "up to 8 training assignments per family"
SALT = "rolewise-v1"


def _digest(obj):
    import hashlib
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def choose_assignments(family, layer_sizes, candidates):
    """Split the family's candidate assignments into train / trained-pairs test / held-out test.

    `candidates` are the assignments the surface construction actually produces, each a list of
    per-layer permutations. The hold-out rule is applied as a filter over them.

    Returns a dict with the three roles and the facts the audit and the paper need, including
    whether the family can support the full contrast.
    """
    H = held_out_pairs(family, layer_sizes)
    h = held_out_assignment(family, layer_sizes)

    admissible = [a for a in candidates if is_admissible_for_training(a, H)]
    # hash order, so the choice does not depend on the order the construction happened to yield
    admissible.sort(key=lambda v: _digest([SALT, family, "rolewise-train", v]))

    if not admissible:
        return {"family": family, "layer_sizes": layer_sizes, "error":
                "no candidate assignment avoids the held-out pairs", "held_out": h}

    # The trained-pairs panel must be an assignment that is NOT trained but whose every pair IS
    # trained. That is only possible when some assignment's pairs are all covered by the others --
    # a new joint assignment of trained pairs. Having two admissible assignments is not enough:
    # the design notes that the [2,3] family has "two admissible assignments that share no pair",
    # so holding either one out leaves the other unable to cover it. Test the condition rather
    # than assume it follows from the count.
    def covered_by_rest(idx, pool):
        rest = set()
        for j, a in enumerate(pool):
            if j != idx:
                rest |= pairs_of(a)
        return not (pairs_of(pool[idx]) - rest)

    spare = next((i for i in range(len(admissible) - 1, -1, -1)
                  if covered_by_rest(i, admissible)), None)
    full = spare is not None

    if full:
        trained_panel = admissible[spare]
        train = [a for i, a in enumerate(admissible) if i != spare][:MAX_TRAIN_ASSIGNMENTS]
        # the cap can drop an assignment that carried a pair the panel needs; if so, pick a panel
        # the kept assignments do cover rather than violate the design
        seen = set()
        for a in train:
            seen |= pairs_of(a)
        if pairs_of(trained_panel) - seen:
            alt = next((a for i, a in enumerate(admissible)
                        if i != spare and a not in train and not (pairs_of(a) - seen)), None)
            if alt is not None:
                trained_panel = alt
            else:
                full = False
                train = admissible[:MAX_TRAIN_ASSIGNMENTS]
                trained_panel = train[0]
    else:
        # the design: "In these families training uses every admissible assignment and
        # G2_trained_pairs is tested on a training assignment (it then equals a seen surface)."
        train = admissible[:MAX_TRAIN_ASSIGNMENTS]
        trained_panel = train[0]

    seen = set()
    for a in train:
        seen |= pairs_of(a)
    missing = pairs_of(trained_panel) - seen

    return {
        "family": family,
        "layer_sizes": layer_sizes,
        "held_out": h,
        "train": train,
        "G2_trained_pairs": trained_panel,
        "G2_heldout_pairs": h,
        "supports_full_contrast": full,
        "n_candidates": len(candidates),
        "n_admissible": len(admissible),
        "n_train": len(train),
        "trained_panel_is_a_training_assignment": trained_panel in train,
        "uncovered_pairs_in_trained_panel": sorted(missing),
    }


def plan_families(plan_rows):
    """plan_rows: [{family, layer_sizes, candidates}] -> per-family selection."""
    out = []
    for r in plan_rows:
        out.append(choose_assignments(r["family"], r["layer_sizes"], r["candidates"]))
    return out


def self_test():
    """Exercise the selection on synthetic families, off-host.

    Uses the full permutation product as the candidate set, which is what the surface construction
    reduces to when every name of every layer is familiar and non-unique.
    """
    import itertools
    print("self-test: assignment selection on synthetic families")
    print("{:14s} {:>10s} {:>10s} {:>8s} {:>8s}  {}".format(
        "layers", "candidates", "admissible", "train", "full?", "panel is a training assignment"))
    print("-" * 86)
    ok = True
    for sizes in ([2, 2], [2, 3], [3, 3], [2, 4], [4, 4], [3, 4]):
        fam = "syn_" + "_".join(map(str, sizes))
        cands = [list(c) for c in itertools.product(*[[list(p) for p in itertools.permutations(range(n))]
                                                      for n in sizes])]
        sel = choose_assignments(fam, sizes, cands)
        if "error" in sel:
            print("  {:14s} ERROR {}".format(str(sizes), sel["error"]))
            ok = False
            continue
        print("  {:14s} {:>10d} {:>10d} {:>8d} {:>8s}  {}".format(
            str(sizes), sel["n_candidates"], sel["n_admissible"], sel["n_train"],
            "yes" if sel["supports_full_contrast"] else "no",
            sel["trained_panel_is_a_training_assignment"]))

        H = held_out_pairs(fam, sizes)
        for a in sel["train"]:
            if pairs_of(a) & H:
                print("    FAIL: a training assignment contains a held-out pair")
                ok = False
        if pairs_of(sel["G2_heldout_pairs"]) - H:
            print("    FAIL: the held-out panel has a pair outside H")
            ok = False
        seen = set()
        for a in sel["train"]:
            seen |= pairs_of(a)
        if pairs_of(sel["G2_trained_pairs"]) - seen:
            print("    FAIL: the trained-pairs panel has an untrained pair")
            ok = False
        if sel["supports_full_contrast"] and sel["trained_panel_is_a_training_assignment"]:
            print("    FAIL: the panel repeats a training assignment although a spare exists")
            ok = False
        if sel["n_train"] > MAX_TRAIN_ASSIGNMENTS:
            print("    FAIL: more than {} training assignments".format(MAX_TRAIN_ASSIGNMENTS))
            ok = False
    print()
    print("self-test " + ("passed" if ok else "FAILED"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", help="JSON: [{family, layer_sizes, candidates}]")
    ap.add_argument("--out", help="directory for the selection and, later, the compiled rows")
    ap.add_argument("--families", help="comma-separated subset")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        return self_test()
    if not a.plan:
        ap.error("--plan is required unless --self-test")

    rows = json.load(open(a.plan))
    if a.families:
        want = set(a.families.split(","))
        rows = [r for r in rows if r["family"] in want]
    sel = plan_families(rows)

    bad = [s for s in sel if "error" in s]
    full = [s for s in sel if s.get("supports_full_contrast")]
    print("{} families: {} support the full contrast, {} reuse a training assignment, {} failed"
          .format(len(sel), len(full), len(sel) - len(full) - len(bad), len(bad)))
    for s in bad:
        print("  ERROR {}: {}".format(s["family"], s["error"]))

    if a.out:
        os.makedirs(a.out, exist_ok=True)
        p = os.path.join(a.out, "rolewise_assignments.json")
        json.dump(sel, open(p, "w"), indent=1)
        print("selection written to {}".format(p))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
