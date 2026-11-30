"""Tests for the role-wise rule and audit, including data that is deliberately wrong.

An audit that passes everything is worth nothing, so most of these build broken data and require
the audit to reject it. The one that matters most is `test_audit_catches_heldout_in_training`: that
is the error which would invalidate the whole experiment and which would not show up during
training.

Run: python3 test_rolewise.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_rolewise import audit  # noqa: E402
from rolewise_rule import (admissible_assignments, held_out_assignment, held_out_pairs,  # noqa: E402
                           is_admissible_for_training, pairs_of, summarise)

FAILS = []


def check(name, cond, detail=""):
    print("  {:58s} {}".format(name, "ok" if cond else "FAIL " + detail))
    if not cond:
        FAILS.append(name)


def row(fam, split, assignment, official=True):
    return {"family_id": fam, "split": split, "layer_permutations": assignment,
            "official_check": official}


def good_data(fam="fam", sizes=(3, 3)):
    """A small, correct dataset: all admissible assignments but one trained, that one tested."""
    sizes = list(sizes)
    adm = admissible_assignments(fam, sizes)
    assert len(adm) >= 2, "this helper needs a family with a spare assignment"
    train, test = adm[:-1], adm[-1]
    rows = [row(fam, "train", a) for a in train]
    rows.append(row(fam, "G2_trained_pairs", test))
    rows.append(row(fam, "G2_heldout_pairs", held_out_assignment(fam, sizes)))
    return rows


# ---------------------------------------------------------------- the rule

def test_rule():
    print("rule")
    # the design states these family shapes explicitly
    check("all-2-name families have exactly one admissible assignment",
          all(summarise("f", s)["n_admissible_assignments"] == 1
              for s in ([2, 2], [2, 2, 2], [2, 2, 2, 2])))
    check("the [2,3] family has exactly two",
          summarise("f", [2, 3])["n_admissible_assignments"] == 2)

    # H must not depend on anything but the family and the salt
    a1 = held_out_assignment("fam_a", [3, 3])
    a2 = held_out_assignment("fam_a", [3, 3])
    a3 = held_out_assignment("fam_b", [3, 3])
    check("H is deterministic for a family", a1 == a2)
    check("H differs between families", a1 != a3)

    # the held-out assignment is a real reassignment wherever one exists
    check("h is not the identity where a layer has >1 name",
          all(p != list(range(len(p))) for p in held_out_assignment("fam", [3, 4])))

    # every admissible assignment really is disjoint from H
    H = held_out_pairs("fam", [3, 3])
    check("every admissible assignment is disjoint from H",
          all(is_admissible_for_training(a, H) for a in admissible_assignments("fam", [3, 3])))
    check("h itself is not admissible for training",
          not is_admissible_for_training(held_out_assignment("fam", [3, 3]), H))


# ---------------------------------------------------------------- the audit

def test_audit_passes_good_data():
    print("audit, correct data")
    problems, summary = audit(good_data())
    check("correct data passes", not problems, str(problems[:2]))
    check("summary counts the rows", summary["rows"] == len(good_data()))


def test_audit_catches_heldout_in_training():
    print("audit, the error that would invalidate the experiment")
    rows = good_data()
    # train on the held-out assignment itself: every pair of it is in H
    rows.append(row("fam", "train", held_out_assignment("fam", [3, 3])))
    problems, _ = audit(rows)
    check("a training row made of held-out pairs is rejected",
          any("held out" in p for p in problems), str(problems[:2]))

    # a subtler one: a single held-out pair smuggled into an otherwise admissible assignment
    rows = good_data()
    h = held_out_assignment("fam", [3, 3])
    sneaky = [list(p) for p in admissible_assignments("fam", [3, 3])[0]]
    sneaky[0] = list(h[0])           # one layer taken from h, the rest admissible
    rows.append(row("fam", "train", sneaky))
    problems, _ = audit(rows)
    check("one held-out layer inside a training row is rejected",
          any("held out" in p for p in problems), str(problems[:2]))


def test_audit_catches_bad_panels():
    print("audit, the test panels")
    rows = [r for r in good_data() if r["split"] != "G2_heldout_pairs"]
    rows.append(row("fam", "G2_heldout_pairs", admissible_assignments("fam", [3, 3])[0]))
    problems, _ = audit(rows)
    check("a held-out panel built from trained pairs is rejected",
          any("outside H" in p for p in problems), str(problems[:2]))

    # a trained-pairs panel containing a pair that never occurred in training
    fam, sizes = "fam", [3, 3]
    adm = admissible_assignments(fam, sizes)
    rows = [row(fam, "train", adm[0]),
            row(fam, "G2_trained_pairs", adm[-1]),
            row(fam, "G2_heldout_pairs", held_out_assignment(fam, sizes))]
    problems, _ = audit(rows)
    check("a trained-pairs panel with an untrained pair is rejected",
          any("never trained" in p for p in problems), str(problems[:2]))


def test_audit_catches_missing_and_failed():
    print("audit, bookkeeping")
    rows = [r for r in good_data() if r["split"] != "G2_trained_pairs"]
    problems, _ = audit(rows)
    check("a missing split is reported",
          any("no rows in split" in p for p in problems), str(problems[:2]))

    rows = good_data()
    rows[0]["official_check"] = False
    problems, _ = audit(rows)
    check("a gold that fails the official check is reported",
          any("official check" in p for p in problems), str(problems[:2]))

    rows = [dict(r) for r in good_data()]
    for r in rows:
        r.pop("official_check")
    problems, _ = audit(rows)
    check("absent gold verdicts are reported rather than assumed",
          any("cannot confirm the golds" in p for p in problems), str(problems[:2]))


def test_audit_small_family():
    print("audit, families that cannot support the contrast")
    fam, sizes = "small", [2, 2]
    adm = admissible_assignments(fam, sizes)
    check("the family has one admissible assignment", len(adm) == 1)
    # the design says G2_trained_pairs is then tested on a training assignment; that must pass
    rows = [row(fam, "train", adm[0]),
            row(fam, "G2_trained_pairs", adm[0]),
            row(fam, "G2_heldout_pairs", held_out_assignment(fam, sizes))]
    problems, _ = audit(rows)
    check("reusing the single training assignment is allowed there", not problems, str(problems[:2]))


def test_compiler_and_audit_agree():
    """End to end: what the compiler chooses must pass the audit, for every family shape.

    These two were written to disagree if either is wrong, so this is the test that matters most.
    It caught a real disagreement once: the audit judged "may the panel repeat a training
    assignment?" by the number of training assignments, while the compiler judged it by whether
    some assignment's pairs are covered by the others. The [2,3] family has two admissible
    assignments that share no pair, so the two rules differ exactly there, and the compiler was
    right.
    """
    import itertools
    from compile_rolewise import choose_assignments
    print("compiler and audit, end to end")
    rows = []
    for sizes in ([2, 2], [2, 3], [3, 3], [2, 4], [4, 4], [3, 4]):
        fam = "e2e_" + "_".join(map(str, sizes))
        cands = [list(c) for c in itertools.product(
            *[[list(p) for p in itertools.permutations(range(n))] for n in sizes])]
        sel = choose_assignments(fam, sizes, cands)
        for a in sel["train"]:
            rows.append(row(fam, "train", a))
        rows.append(row(fam, "G2_trained_pairs", sel["G2_trained_pairs"]))
        rows.append(row(fam, "G2_heldout_pairs", sel["G2_heldout_pairs"]))
    problems, summary = audit(rows)
    check("the compiler's choice passes the independent audit", not problems, str(problems[:2]))
    check("every family got all three splits",
          all(len(v) == 3 for v in summary["per_family"].values()), str(summary["per_family"]))


def test_two_assignments_sharing_no_pair():
    """The [2,3] case: two admissible assignments, but neither can be held out."""
    import itertools
    from compile_rolewise import choose_assignments
    print("the [2,3] family")
    sizes = [2, 3]
    fam = "f23"
    cands = [list(c) for c in itertools.product(
        *[[list(p) for p in itertools.permutations(range(n))] for n in sizes])]
    sel = choose_assignments(fam, sizes, cands)
    check("it has two admissible assignments", sel["n_admissible"] == 2)
    check("but cannot support the full contrast", not sel["supports_full_contrast"])
    check("so the panel reuses a training assignment",
          sel["trained_panel_is_a_training_assignment"])
    check("and no pair of the panel is untrained", not sel["uncovered_pairs_in_trained_panel"])


def main():
    for t in (test_rule, test_audit_passes_good_data, test_audit_catches_heldout_in_training,
              test_audit_catches_bad_panels, test_audit_catches_missing_and_failed,
              test_audit_small_family, test_compiler_and_audit_agree,
              test_two_assignments_sharing_no_pair):
        t()
        print()
    if FAILS:
        print("{} FAILED: {}".format(len(FAILS), ", ".join(FAILS)))
        return 1
    print("all tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
