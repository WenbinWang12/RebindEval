"""Build the role-wise iGSM name plan of DESIGN_ROLEWISE_4SCALE.json, and audit it.

The main iGSM data (arm SC) covers 75-100% of every family's role-name pairs in training, so its
G2 measures "new joint assignment", not "new role-name pair". This builds the plan that separates
them, per the registered design:

  h_l      one permutation per layer, fixed by a hash of (family, layer, salt 'rolewise-v1'),
           without reference to any model result.  H = the pairs of (h_1, ..., h_L).
  train    assignments whose every layer permutation shares NO pair with h_l -- that is, differs
           from h_l in every position.  Up to 8 are drawn hash-balanced.
  G2_heldout_pairs   the assignment (h_1, ..., h_L) itself: every pair is in H.
  G2_trained_pairs   one admissible assignment that is NOT a training assignment and whose every
                     pair occurs in some training assignment.

A "role-name pair" is (layer, slot, name), so two assignments share no pair exactly when their
permutations differ in every position. Over the 16 families this leaves 1 admissible assignment
for 2 names, 2 for 3 and 9 for 4, which is what the design states.

Candidate assignments come from v1's own hash-sorted walk, deduplicated by effective mapping
signature, so an assignment that renders identically to another is never counted as distinct --
the same rule the main data uses.

This writes the plan and an audit; it compiles no rows and touches no GPU.

Usage: python rolewise_plan.py --out <dir> [--report-only]
"""
import argparse
import collections
import contextlib
import io
import itertools
import json
import os
import sys
from pathlib import Path

ROOT = Path("/research/nfs_liu_1736/wang.21020/Muon_reasoning")
V3_CODE = ROOT / "scripts/rr_surface_v3_20261021"
SALT = "rolewise-v1"

os.environ.update(CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

sys.path.insert(0, str(V3_CODE))
with contextlib.redirect_stdout(io.StringIO()):
    import surface_compile_v3 as v3          # binds and verifies the frozen v1 code and plan
sc = v3.sc

MAX_TRAIN = 8          # "Up to 8 training assignments per family are drawn (hash-balanced)"


def shares_no_pair(a, b):
    """True when permutations a and b share no (slot, name) pair, i.e. differ everywhere."""
    return all(x != y for x, y in zip(a, b))


def held_out_permutation(family, layer, n):
    """The permutation h_l, fixed by a hash of (family, layer, salt), independent of any result."""
    perms = sorted(itertools.permutations(range(n)))
    return list(min(perms, key=lambda q: sc.digest([SALT, family, "layer", layer, list(q)])))


def family_rolewise(builder, family, source):
    p = builder.base(source)
    known = builder.seen_names(p, family)
    sizes = [len(names) for names in p.N]
    # every effective assignment this family has; the huge `needed` enumerates the whole walk
    with contextlib.redirect_stdout(io.StringIO()):
        every = v3.distinct_name_maps(builder, family, p, known, 10 ** 9)

    h = [held_out_permutation(family, l, n) for l, n in enumerate(sizes)]
    by_perms = {json.dumps(e["layer_permutations"]): e for e in every}
    h_entry = by_perms.get(json.dumps(h))

    admissible = [e for e in every
                  if all(shares_no_pair(e["layer_permutations"][l], h[l]) for l in range(len(sizes)))]

    # hash-balanced draw, deterministic and independent of any model result
    admissible_sorted = sorted(
        admissible, key=lambda e: sc.digest([SALT, family, "train-draw", e["layer_permutations"]]))
    n_train = min(MAX_TRAIN, len(admissible_sorted))
    # leave one admissible assignment out for G2_trained_pairs where the family allows it
    if len(admissible_sorted) > 1 and n_train == len(admissible_sorted):
        n_train -= 1
    train = admissible_sorted[:n_train]
    rest = admissible_sorted[n_train:]

    trained_pairs = set()
    for e in train:
        for l, perm in enumerate(e["layer_permutations"]):
            for slot, name in enumerate(perm):
                trained_pairs.add((l, slot, name))

    def all_pairs_trained(e):
        return all((l, slot, name) in trained_pairs
                   for l, perm in enumerate(e["layer_permutations"])
                   for slot, name in enumerate(perm))

    g2_trained = next((e for e in rest if all_pairs_trained(e)), None)
    supports = g2_trained is not None
    if not supports and train:
        # families with a single admissible assignment: G2_trained_pairs is a training assignment,
        # as the design prescribes ("it then equals a seen surface")
        g2_trained = train[0]

    return {
        "family_id": family, "layer_sizes": sizes,
        "held_out_permutations": h,
        "held_out_is_effective": h_entry is not None,
        "n_effective_assignments": len(every),
        "n_admissible": len(admissible),
        "n_train": len(train),
        "train_layer_permutations": [e["layer_permutations"] for e in train],
        "g2_trained_pairs": g2_trained["layer_permutations"] if g2_trained else None,
        "g2_trained_is_a_training_assignment": not supports,
        "g2_heldout_pairs": h,
        "supports_full_contrast": supports,
    }


def audit(fams):
    """Every check the design demands of the compiled plan, before any row is written."""
    problems = []
    for f, d in sorted(fams.items()):
        h = d["held_out_permutations"]
        # no training assignment may contain a pair of H
        for perms in d["train_layer_permutations"]:
            for l, perm in enumerate(perms):
                if not shares_no_pair(perm, h[l]):
                    problems.append("%s: a training assignment shares a pair with H in layer %d" % (f, l))
        # G2_heldout_pairs must be exactly H
        if d["g2_heldout_pairs"] != h:
            problems.append("%s: G2_heldout_pairs is not the held-out assignment" % f)
        # H must be renderable as a distinct surface, or the panel is not a real surface
        if not d["held_out_is_effective"]:
            problems.append("%s: the held-out assignment is NOT an effective surface" % f)
        # G2_trained_pairs must use only trained pairs
        if d["g2_trained_pairs"] is None:
            problems.append("%s: no G2_trained_pairs assignment" % f)
        if d["n_train"] == 0:
            problems.append("%s: no training assignment" % f)
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        builder = v3.BuilderV2(ROOT)
    grouped = collections.defaultdict(list)
    for source in builder.train:
        grouped[source["family_id"]].append(source)
    if len(grouped) != 16 or any(len(rs) != 256 for rs in grouped.values()):
        raise ValueError("expected 16 families x 256 numeric training parents")

    fams = {}
    for f, rs in sorted(grouped.items()):
        fams[f] = family_rolewise(builder, f, sorted(rs, key=lambda r: r["id"])[0])

    print("%-9s %-14s %6s %6s %6s %7s  %s"
          % ("family", "layers", "effec", "admis", "train", "G2trn", "supports full contrast"))
    for f, d in sorted(fams.items()):
        print("%-9s %-14s %6d %6d %6d %7s  %s"
              % (f, d["layer_sizes"], d["n_effective_assignments"], d["n_admissible"],
                 d["n_train"], "new" if d["supports_full_contrast"] else "=train",
                 "yes" if d["supports_full_contrast"] else "NO (by design)"))

    n_full = sum(1 for d in fams.values() if d["supports_full_contrast"])
    print()
    print("families supporting the full contrast: %d of %d  (design says 10 of 16)" % (n_full, len(fams)))
    print("held-out assignment effective in all families: %s"
          % all(d["held_out_is_effective"] for d in fams.values()))

    problems = audit(fams)
    print()
    if problems:
        print("AUDIT FAILED (%d):" % len(problems))
        for p in problems[:20]:
            print("   -", p)
    else:
        print("AUDIT PASSED: no training assignment contains a held-out pair; every")
        print("   G2_heldout_pairs is exactly H; every G2_trained_pairs uses trained pairs only.")

    if args.out and not args.report_only:
        args.out.mkdir(parents=True, exist_ok=True)
        plan = {"protocol": "RR-rolewise-v1", "salt": SALT,
                "selection_uses_model_results": False,
                "design": "DESIGN_ROLEWISE_4SCALE.json",
                "max_train_assignments": MAX_TRAIN,
                "families": fams,
                "audit_problems": problems}
        (args.out / "rolewise_name_plan.json").write_text(
            json.dumps(plan, indent=1, sort_keys=True), encoding="utf-8")
        print("\nwrote %s" % (args.out / "rolewise_name_plan.json"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
