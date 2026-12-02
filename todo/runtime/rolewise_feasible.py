"""Is the role-wise hold-out rule feasible at all, for every family?

rolewise_plan.py applied the registered rule literally -- h_l = the hash-first permutation of each
layer -- and four families failed:

  q0_f1 [3,3,3,3]   0 admissible training assignments
  q0_f2, q2_f2, q3_f2   the held-out assignment is not an EFFECTIVE surface (it renders
                        identically to another assignment, so it is not a distinct problem)

The design's arithmetic (1 admissible for 2 names, 2 for 3, 9 for 4) is pure combinatorics over
permutations. The real families also carry an effectiveness constraint: a name that never appears
in the rendered text makes whole groups of permutations render the same, so the usable assignment
set is smaller than n! per layer, and sometimes much smaller.

This sweeps EVERY candidate h per family and reports how many would work, so the question
"is the design repairable by a different blind choice of h, or structurally impossible here?"
is answered with data rather than argument. It writes nothing and touches no GPU.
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
    """Given candidate h, return (admissible count, supports full contrast)."""
    admissible = [p for p in every_perms
                  if all(shares_no_pair(p[l], h[l]) for l in range(len(h)))]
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

    print("%-9s %-14s %8s %8s %9s %9s  %s"
          % ("family", "layers", "total", "effectiv", "h usable", "h full", "verdict"))
    summary = {}
    # Only the families the literal rule failed on need the sweep; the sweep is quadratic in the
    # effective-assignment count and the large families already work.
    only = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else None
    for f, rs in sorted(grouped.items()):
        if only and f not in only:
            continue
        source = sorted(rs, key=lambda r: r["id"])[0]
        p = builder.base(source)
        known = builder.seen_names(p, f)
        sizes = [len(n) for n in p.N]
        with contextlib.redirect_stdout(io.StringIO()):
            every = v3.distinct_name_maps(builder, f, p, known, 10 ** 9)
        every_perms = [e["layer_permutations"] for e in every]
        eff = {json.dumps(x) for x in every_perms}

        total = 1
        for n in sizes:
            total *= len(list(itertools.permutations(range(n))))

        # every candidate h that is itself an effective surface
        usable = full = 0
        for h in every_perms:
            n_adm, ok = evaluate_h(every_perms, h)
            if n_adm > 0:
                usable += 1
            if ok:
                full += 1
        # per-layer effective permutation counts, which is what actually limits the rule
        per_layer = []
        for l in range(len(sizes)):
            per_layer.append(len({json.dumps(x[l]) for x in every_perms}))
        verdict = ("ok" if full > 0 else
                   ("no h supports the contrast" if usable > 0 else "RULE IMPOSSIBLE"))
        print("%-9s %-14s %8d %8d %9d %9d  %s"
              % (f, sizes, total, len(eff), usable, full, verdict))
        summary[f] = {"sizes": sizes, "total": total, "effective": len(eff),
                      "effective_perms_per_layer": per_layer,
                      "h_usable": usable, "h_full": full, "verdict": verdict}

    print()
    print("per-layer effective permutation counts (n! would be the design's assumption):")
    for f, d in sorted(summary.items()):
        want = [len(list(itertools.permutations(range(n)))) for n in d["sizes"]]
        flag = "" if d["effective_perms_per_layer"] == want else "   <-- fewer than n!"
        print("   %-9s sizes %-14s effective/layer %-14s n!/layer %s%s"
              % (f, d["sizes"], d["effective_perms_per_layer"], want, flag))

    bad = [f for f, d in summary.items() if d["h_full"] == 0]
    print()
    print("families where NO choice of h supports the full contrast: %d %s" % (len(bad), sorted(bad)))
    impossible = [f for f, d in summary.items() if d["h_usable"] == 0]
    print("families where NO choice of h admits any training assignment: %d %s"
          % (len(impossible), sorted(impossible)))


if __name__ == "__main__":
    main()
