"""Audit compiled role-wise data against the hold-out rule, independently of the compiler.

`DESIGN_ROLEWISE_4SCALE.json` makes this a prerequisite, not an option:

    execution.steps_before_any_run
      1. compile the role-wise data with the iGSM surface compiler extended by the hold-out rule
      2. audit: no training row contains a pair of H; G2_trained_pairs rows contain only trained
         pairs and are no training assignment where the family allows it; G2_heldout_pairs rows
         contain only pairs of H; every gold solution passes the official check

The reason it is a separate program: a compiler that builds the wrong assignments and an audit that
re-uses the compiler's own view of what it built would agree with each other and report success.
So this reads the compiled rows, re-derives H from `rolewise_rule.py`, and compares. The only thing
shared is the rule itself, which is the part written to be read.

What it cannot catch: if `rolewise_rule.py` is wrong, both sides are wrong together. That module
is therefore short, has no dependency on the compiler, and is checked separately against the
family counts the design states.

Usage:
  python3 audit_rolewise.py <data dir> [--plan family_plan.json] [--json report.json]

Exit 0 only if every check passes. Anything else means the data must not be trained on.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rolewise_rule import held_out_pairs, pairs_of  # noqa: E402

SPLITS = ("train", "G2_trained_pairs", "G2_heldout_pairs")


def load_rows(path):
    """Compiled rows, one JSON object per line, from a file or every *.jsonl in a directory."""
    files = []
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if name.endswith(".jsonl"):
                files.append(os.path.join(path, name))
    else:
        files = [path]
    if not files:
        raise SystemExit("no .jsonl found under {}".format(path))
    rows = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for ln, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise SystemExit("{}:{}: {}".format(f, ln, e))
    return rows, files


def audit(rows, plan=None):
    problems = []
    note = problems.append

    by_split = collections.Counter(r.get("split", "?") for r in rows)
    families = sorted({r["family_id"] for r in rows if "family_id" in r})
    if not families:
        note("no row carries a family_id")
        return problems, {}

    # the layer sizes of a family, taken from the rows themselves so the audit needs no other input
    sizes = {}
    for r in rows:
        a = r.get("layer_permutations")
        if a and r.get("family_id"):
            s = [len(p) for p in a]
            prev = sizes.setdefault(r["family_id"], s)
            if prev != s:
                note("{}: rows disagree on layer sizes, {} and {}".format(r["family_id"], prev, s))

    trained_pairs = collections.defaultdict(set)
    train_assignments = collections.defaultdict(set)
    stats = collections.defaultdict(lambda: collections.Counter())

    for r in rows:
        fam, split = r.get("family_id"), r.get("split")
        a = r.get("layer_permutations")
        if fam is None or split is None or a is None:
            note("a row lacks family_id, split or layer_permutations: {}".format(
                {k: r.get(k) for k in ("family_id", "split", "id")}))
            continue
        if split not in SPLITS:
            note("{}: unknown split {!r}".format(fam, split))
            continue
        stats[fam][split] += 1
        if split == "train":
            trained_pairs[fam] |= pairs_of(a)
            train_assignments[fam].add(json.dumps(a))

    for fam in families:
        if fam not in sizes:
            note("{}: no layer sizes".format(fam))
            continue
        H = held_out_pairs(fam, sizes[fam])

        # check 1: no training row contains a pair of H
        bad = trained_pairs[fam] & H
        if bad:
            note("{}: {} training pair(s) are held out, e.g. {}".format(
                fam, len(bad), sorted(bad)[:3]))

        for r in rows:
            if r.get("family_id") != fam:
                continue
            a = r.get("layer_permutations")
            split = r.get("split")
            if a is None:
                continue
            p = pairs_of(a)

            # check 2: the held-out panel uses only held-out pairs
            if split == "G2_heldout_pairs" and (p - H):
                note("{}: a G2_heldout_pairs row has {} pair(s) outside H".format(fam, len(p - H)))

            # check 3: the trained-pairs panel uses only pairs seen in training
            if split == "G2_trained_pairs":
                unseen = p - trained_pairs[fam]
                if unseen:
                    note("{}: a G2_trained_pairs row has {} pair(s) never trained, e.g. {}".format(
                        fam, len(unseen), sorted(unseen)[:3]))
                # and, where the family allows it, is not itself a training assignment.
                # "Allows it" is not "has more than one training assignment": the design notes
                # that the [2,3] family has two admissible assignments that share no pair, so
                # holding either out leaves the other unable to cover it. The real condition is
                # that some training assignment's pairs are all covered by the others, which is
                # what makes a new joint assignment of trained pairs possible.
                if json.dumps(a) in train_assignments[fam]:
                    pool = [json.loads(s) for s in train_assignments[fam]]
                    spare = any(
                        not (pairs_of(pool[i]) - set().union(
                            *[pairs_of(x) for j, x in enumerate(pool) if j != i] or [set()]))
                        for i in range(len(pool)))
                    if spare:
                        note("{}: a G2_trained_pairs row repeats a training assignment although "
                             "the family has a spare one whose pairs the others cover".format(fam))

        for split in SPLITS:
            if stats[fam][split] == 0:
                note("{}: no rows in split {}".format(fam, split))

    # check 4: every gold solution passes the official check, if the rows carry the verdict
    checked = sum(1 for r in rows if "official_check" in r or "gold_official" in r)
    failed = [r for r in rows
              if (r.get("official_check") is False or r.get("gold_official") is False)]
    if failed:
        note("{} row(s) have a gold solution that fails the official check".format(len(failed)))
    elif checked == 0:
        note("no row carries an official-check verdict; the audit cannot confirm the golds "
             "(compile with the verdict recorded, or run the official validator separately)")

    summary = {
        "rows": len(rows),
        "families": len(families),
        "by_split": dict(by_split),
        "golds_with_verdict": checked,
        "per_family": {f: dict(stats[f]) for f in families},
        "train_assignments": {f: len(train_assignments[f]) for f in families},
    }
    return problems, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="compiled .jsonl file or a directory of them")
    ap.add_argument("--json", help="write the report here")
    a = ap.parse_args()

    rows, files = load_rows(a.data)
    print("read {} rows from {} file(s)".format(len(rows), len(files)))
    problems, summary = audit(rows)

    print()
    for k, v in sorted(summary.get("by_split", {}).items()):
        print("  {:22s} {}".format(k, v))
    print("  {:22s} {}".format("families", summary.get("families")))
    print("  {:22s} {}".format("golds with a verdict", summary.get("golds_with_verdict")))

    print()
    if problems:
        print("AUDIT FAILED: {} problem(s)".format(len(problems)))
        for p in problems[:40]:
            print("  - {}".format(p))
        if len(problems) > 40:
            print("  ... and {} more".format(len(problems) - 40))
    else:
        print("AUDIT PASSED: no training row contains a held-out pair; the held-out panel uses "
              "only held-out pairs; the trained-pairs panel uses only trained pairs")

    if a.json:
        json.dump({"problems": problems, "summary": summary}, open(a.json, "w"), indent=1)
        print("\nreport written to {}".format(a.json))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
