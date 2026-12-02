"""Exact family count under the HYBRID role-wise rule, before anything is compiled.

The hybrid rule, as instructed:
  - a family where the ORIGINAL rule is feasible keeps the original rule, unchanged;
  - only where the original rule is infeasible does the family hold out pairs in a subset of
    layers, the subset being the layers that carry enough distinct effective permutations.

So the seven families that support the full contrast under the original rule give results
identical to the "accept 7 families" option, and that subset stays available as a secondary
analysis. No result is consulted anywhere: h is chosen in hash order over effective assignments.

Two subset rules are evaluated, because the obvious one is not obviously the right one:
  S>=3    the layers with at least 3 distinct effective permutations (the instruction, read literally)
  Smax    the largest subset of layers that admits any training assignment at all (the best case)

The quantity the paper would have to report is also computed here: `moved_fraction`, the share of
role-name pairs in a Rebind problem that the model has never seen, which is
  (names in held-out layers) / (names in the family).
Under the original rule it is 1.0 by construction; under a relaxed subset it is smaller, and the
effect is diluted in proportion.

Writes nothing, touches no GPU.
"""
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
    import surface_compile_v3 as v3
sc = v3.sc

MAX_TRAIN = 8
# the four families the original rule cannot serve (rolewise_best_case.py)
IMPOSSIBLE = ["q0_f1", "q0_f2", "q2_f2", "q3_f2"]


def shares_no_pair(a, b):
    return all(x != y for x, y in zip(a, b))


def evaluate(every_perms, h, S):
    """Admissible count and full-contrast support, holding out only the layers in S."""
    admissible = [p for p in every_perms if all(shares_no_pair(p[l], h[l]) for l in S)]
    if not admissible:
        return 0, False
    n_train = min(MAX_TRAIN, len(admissible))
    if len(admissible) > 1 and n_train == len(admissible):
        n_train -= 1
    train, rest = admissible[:n_train], admissible[n_train:]
    trained = set()
    for perms in train:
        for l, perm in enumerate(perms):
            for slot, name in enumerate(perm):
                trained.add((l, slot, name))
    ok = any(all((l, slot, name) in trained
                 for l, perm in enumerate(p) for slot, name in enumerate(perm))
             for p in rest)
    return len(admissible), ok


def best_h(every_perms, family, S):
    """First h in hash order that admits training; prefers one supporting the full contrast."""
    if not S:
        return None
    ordered = sorted(every_perms, key=lambda q: sc.digest([SALT, family, "heldout-choice", q]))
    fallback = None
    for h in ordered:
        n_adm, ok = evaluate(every_perms, h, S)
        if ok:
            return h, n_adm, True
        if n_adm > 0 and fallback is None:
            fallback = (h, n_adm, False)
    return fallback


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        builder = v3.BuilderV2(ROOT)
    grouped = collections.defaultdict(list)
    for s in builder.train:
        grouped[s["family_id"]].append(s)

    print("Only the four families the ORIGINAL rule cannot serve are relaxed.")
    print("The other twelve keep the original rule and are unchanged.")
    print()
    print("%-9s %-14s %-16s %-10s %6s %6s %7s  %s"
          % ("family", "layers", "eff perms/layer", "subset", "admis", "full", "moved", "verdict"))

    rescued = rescued_full = 0
    rows = []
    for f in IMPOSSIBLE:
        rs = grouped[f]
        source = sorted(rs, key=lambda r: r["id"])[0]
        p = builder.base(source)
        known = builder.seen_names(p, f)
        sizes = [len(n) for n in p.N]
        with contextlib.redirect_stdout(io.StringIO()):
            every = v3.distinct_name_maps(builder, f, p, known, 10 ** 9)
        every_perms = [e["layer_permutations"] for e in every]
        per_layer = [len({json.dumps(x[l]) for x in every_perms}) for l in range(len(sizes))]
        total_names = sum(sizes)

        # rule as instructed: hold out in the layers with >= 3 distinct effective permutations
        S3 = [l for l in range(len(sizes)) if per_layer[l] >= 3]
        got3 = best_h(every_perms, f, S3)
        moved3 = sum(sizes[l] for l in S3) / total_names if S3 else 0.0

        # best case: the largest subset of layers that admits any training assignment
        gotmax, Smax = None, []
        for k in range(len(sizes), 0, -1):
            for S in itertools.combinations(range(len(sizes)), k):
                g = best_h(every_perms, f, list(S))
                if g and g[1] > 0:
                    gotmax, Smax = g, list(S)
                    break
            if gotmax:
                break
        movedmax = sum(sizes[l] for l in Smax) / total_names if Smax else 0.0

        for label, S, got, moved in (("S>=3", S3, got3, moved3), ("Smax", Smax, gotmax, movedmax)):
            if got:
                h, n_adm, ok = got
                verdict = "full contrast" if ok else "trains; G2_trained = a training assignment"
            else:
                n_adm, ok, verdict = 0, False, "still impossible"
            print("%-9s %-14s %-16s %-10s %6d %6s %6.0f%%  %s"
                  % (f, sizes, per_layer, "%s %s" % (label, S), n_adm,
                     "yes" if ok else "no", 100 * moved, verdict))
            if label == "S>=3":
                rows.append((f, n_adm > 0, ok, moved))
        print()

    rescued = sum(1 for r in rows if r[1])
    rescued_full = sum(1 for r in rows if r[2])

    print("=" * 76)
    print("EXACT COUNT UNDER THE HYBRID RULE (S>=3 applied only to the four)")
    print("=" * 76)
    print("  original rule, unchanged      : 12 families trainable, 7 with the full contrast")
    print("  relaxed families rescued      : %d of 4   (%s)"
          % (rescued, ", ".join(r[0] for r in rows if r[1]) or "none"))
    print("  of those, with full contrast  : %d" % rescued_full)
    print()
    print("  TOTAL trainable               : %d of 16" % (12 + rescued))
    print("  TOTAL with the full contrast  : %d of 16   <- the primary reading rests on this"
          % (7 + rescued_full))
    print()
    if rescued:
        print("  moved fraction in the relaxed families (1.0 under the original rule):")
        for f, train_ok, ok, moved in rows:
            if train_ok:
                print("     %-9s %.0f%% of role-name pairs are unseen in a Rebind problem"
                      % (f, 100 * moved))
    print()
    print("  GATE: the instruction was to drop this if only 2-3 families come back.")
    print("        rescued = %d, full-contrast total = %d of 16." % (rescued, 7 + rescued_full))


if __name__ == "__main__":
    main()
