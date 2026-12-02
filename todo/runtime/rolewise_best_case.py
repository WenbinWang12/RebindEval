"""Best case for the role-wise hold-out rule under ANY blind choice of h, all 16 families.

rolewise_plan.py applied the registered rule literally and four families failed. rolewise_feasible.py
showed why for those four, and that no choice of h repairs them. This settles the remaining twelve,
so the decision about the design rests on the whole table rather than on a sample.

The rule needs, per family, a held-out assignment h such that
  (1) h is an EFFECTIVE surface -- it renders differently from every other assignment, or the
      G2_heldout_pairs panel is not a distinct problem at all; and
  (2) at least one effective assignment shares no pair with h in any layer, to train on; and
  (3) ideally a further admissible assignment whose pairs all occur in training, to be
      G2_trained_pairs -- without it the family cannot separate "new pair" from "new assignment".

h is searched in hash order over the effective assignments, so the choice stays blind to any model
result, and the search stops at the first h that satisfies (3), else the first that satisfies (2).

The binding constraint is that a layer can have fewer effective permutations than n!: when a layer
has only ONE, every assignment uses the same permutation there, so no assignment can differ from h
in that layer and the rule is impossible however h is chosen.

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


def shares_no_pair(a, b):
    return all(x != y for x, y in zip(a, b))


def evaluate_h(every_perms, h):
    admissible = [p for p in every_perms if all(shares_no_pair(p[l], h[l]) for l in range(len(h)))]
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


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        builder = v3.BuilderV2(ROOT)
    grouped = collections.defaultdict(list)
    for s in builder.train:
        grouped[s["family_id"]].append(s)

    rows = []
    for f, rs in sorted(grouped.items()):
        source = sorted(rs, key=lambda r: r["id"])[0]
        p = builder.base(source)
        known = builder.seen_names(p, f)
        sizes = [len(n) for n in p.N]
        with contextlib.redirect_stdout(io.StringIO()):
            every = v3.distinct_name_maps(builder, f, p, known, 10 ** 9)
        every_perms = [e["layer_permutations"] for e in every]
        per_layer = [len({json.dumps(x[l]) for x in every_perms}) for l in range(len(sizes))]

        # a layer with a single effective permutation makes the rule impossible outright
        if min(per_layer) <= 1:
            rows.append((f, sizes, per_layer, len(every), "-", 0, False, "IMPOSSIBLE: a layer has 1 effective perm"))
            continue

        ordered = sorted(every_perms, key=lambda q: sc.digest([SALT, f, "heldout-choice", q]))
        best = None
        for h in ordered:
            n_adm, ok = evaluate_h(every_perms, h)
            if ok:
                best = (h, n_adm, True)
                break
            if n_adm > 0 and best is None:
                best = (h, n_adm, False)
        if best is None:
            rows.append((f, sizes, per_layer, len(every), "-", 0, False, "IMPOSSIBLE: no h admits training"))
        else:
            h, n_adm, ok = best
            rows.append((f, sizes, per_layer, len(every), "found", n_adm, ok,
                         "full contrast" if ok else "trains, but G2_trained = a training assignment"))

    print("%-9s %-14s %-16s %7s %7s %6s  %s"
          % ("family", "layers", "eff perms/layer", "effect", "admiss", "full", "verdict"))
    for f, sizes, per_layer, n_eff, found, n_adm, ok, verdict in rows:
        print("%-9s %-14s %-16s %7d %7d %6s  %s"
              % (f, sizes, per_layer, n_eff, n_adm, "yes" if ok else "no", verdict))

    n_full = sum(1 for r in rows if r[6])
    n_train_ok = sum(1 for r in rows if r[5] > 0)
    n_dead = sum(1 for r in rows if r[5] == 0)
    print()
    print("BEST CASE over any blind choice of h:")
    print("  families that can be trained under the rule : %2d of 16" % n_train_ok)
    print("  families supporting the FULL contrast       : %2d of 16   (design assumes 10)" % n_full)
    print("  families where the rule is impossible       : %2d of 16   %s"
          % (n_dead, [r[0] for r in rows if r[5] == 0]))


if __name__ == "__main__":
    main()
