"""The role-wise iGSM name plan, under the re-registered rule. Builds it, audits it, writes it.

RULE (re-registered 2026-12-02; see AMENDMENT_ROLEWISE_20261202.md for why):

  Per family, hold out role-name pairs in the subset S of layers that maximizes the number of
  names held out, subject to there being at least one admissible training assignment. Ties are
  broken in hash order. The held-out assignment h is then the first effective assignment, in hash
  order, that admits training; among those, one supporting the full contrast is preferred.

This single rule subsumes the original registered rule: when holding out EVERY layer is feasible,
that subset maximizes the names held out, so S is all layers and the family is unchanged. Twelve of
the sixteen families are in that case. Only the four where it is infeasible relax, and they relax
no further than their structure forces.

  H                  the pairs (layer, slot, name) of h, restricted to the layers in S
  train              assignments differing from h in every slot of every layer of S; up to 8,
                     drawn hash-balanced, leaving one admissible assignment out where possible
  G2_heldout_pairs   h itself: in the layers of S no name holds a role it held in training
  G2_trained_pairs   an admissible assignment that is not a training assignment and whose every
                     pair occurs in training

Nothing here consults a model result: h, the subset and the draw are fixed by hashes of the family
identity and the salt alone.

`moved_fraction` is recorded per family, and must be carried per problem by the compiler: it is the
share of role-name pairs that are unseen in a Rebind problem, 1.0 under the original rule and less
where a family relaxed. The effect is diluted in proportion, so the paper reports it alongside the
contrast, and can test whether the deficit grows with it.

Usage: python rolewise_build_plan.py --out <dir> [--report-only]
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
PROTOCOL = "RR-rolewise-v1"

os.environ.update(CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, str(V3_CODE))
with contextlib.redirect_stdout(io.StringIO()):
    import surface_compile_v3 as v3
sc = v3.sc

MAX_TRAIN = 8
# the seven families that support the full contrast under the ORIGINAL rule, registered here as a
# secondary analysis so that the stricter reading is available without choosing between the two
ORIGINAL_FULL = ["q0_f3", "q1_f1", "q1_f2", "q2_f0", "q2_f1", "q3_f0", "q3_f3"]


def shares_no_pair(a, b):
    return all(x != y for x, y in zip(a, b))


def admissible_for(every_perms, h, S):
    return [p for p in every_perms if all(shares_no_pair(p[l], h[l]) for l in S)]


def split_train(admissible):
    n_train = min(MAX_TRAIN, len(admissible))
    if len(admissible) > 1 and n_train == len(admissible):
        n_train -= 1
    return admissible[:n_train], admissible[n_train:]


def trained_pair_set(train):
    out = set()
    for perms in train:
        for l, perm in enumerate(perms):
            for slot, name in enumerate(perm):
                out.add((l, slot, name))
    return out


def evaluate(every_perms, h, S, family):
    adm = admissible_for(every_perms, h, S)
    if not adm:
        return None
    adm = sorted(adm, key=lambda q: sc.digest([SALT, family, "train-draw", q]))
    train, rest = split_train(adm)
    trained = trained_pair_set(train)
    g2t = next((p for p in rest
                if all((l, slot, name) in trained
                       for l, perm in enumerate(p) for slot, name in enumerate(perm))), None)
    return {"n_admissible": len(adm), "train": train, "rest": rest,
            "g2_trained_pairs": g2t, "full": g2t is not None}


def choose(every_perms, sizes, family):
    """The subset S and held-out assignment h the rule prescribes."""
    order = sorted(range(len(sizes)),
                   key=lambda l: sc.digest([SALT, family, "layer-order", l]))
    best = None
    for k in range(len(sizes), 0, -1):
        cands = []
        for S in itertools.combinations(range(len(sizes)), k):
            cands.append((-sum(sizes[l] for l in S),
                          sc.digest([SALT, family, "subset-tiebreak", list(S)]), list(S)))
        for _, _, S in sorted(cands):
            hs = sorted(every_perms, key=lambda q: sc.digest([SALT, family, "heldout-choice", q]))
            fallback = None
            for h in hs:
                res = evaluate(every_perms, h, S, family)
                if res is None:
                    continue
                if res["full"]:
                    return S, h, res
                if fallback is None:
                    fallback = (S, h, res)
            if fallback and best is None:
                best = fallback
        if best:
            return best
    return None


def build(builder, family, source):
    p = builder.base(source)
    known = builder.seen_names(p, family)
    sizes = [len(n) for n in p.N]
    with contextlib.redirect_stdout(io.StringIO()):
        every = v3.distinct_name_maps(builder, family, p, known, 10 ** 9)
    every_perms = [e["layer_permutations"] for e in every]
    sig = {json.dumps(e["layer_permutations"]): e for e in every}

    picked = choose(every_perms, sizes, family)
    if picked is None:
        return {"family_id": family, "layer_sizes": sizes, "feasible": False}
    S, h, res = picked
    moved = sum(sizes[l] for l in S) / sum(sizes)
    held_out_pairs = sorted((l, slot, name) for l in S
                            for slot, name in enumerate(h[l]))
    return {
        "family_id": family, "layer_sizes": sizes, "feasible": True,
        "held_out_layers": S,
        "relaxed": S != list(range(len(sizes))),
        "moved_fraction": moved,
        "held_out_permutations": h,
        "held_out_pairs": [list(x) for x in held_out_pairs],
        "held_out_is_effective": json.dumps(h) in sig,
        "n_effective_assignments": len(every),
        "n_admissible": res["n_admissible"],
        "train_layer_permutations": res["train"],
        "g2_trained_pairs": res["g2_trained_pairs"] or res["train"][0],
        "g2_trained_is_a_training_assignment": res["g2_trained_pairs"] is None,
        "g2_heldout_pairs": h,
        "supports_full_contrast": res["full"],
        "in_original_rule_subset": family in ORIGINAL_FULL,
    }


def audit(fams):
    problems = []
    for f, d in sorted(fams.items()):
        if not d.get("feasible"):
            problems.append("%s: no feasible configuration at all" % f)
            continue
        S, h = d["held_out_layers"], d["held_out_permutations"]
        for perms in d["train_layer_permutations"]:
            for l in S:
                if not shares_no_pair(perms[l], h[l]):
                    problems.append("%s: a training assignment shares a held-out pair in layer %d" % (f, l))
        if d["g2_heldout_pairs"] != h:
            problems.append("%s: G2_heldout_pairs is not h" % f)
        if not d["held_out_is_effective"]:
            problems.append("%s: the held-out assignment is not an effective surface" % f)
        trained = trained_pair_set(d["train_layer_permutations"])
        for l, perm in enumerate(d["g2_trained_pairs"]):
            for slot, name in enumerate(perm):
                if (l, slot, name) not in trained:
                    problems.append("%s: G2_trained_pairs uses an untrained pair (%d,%d,%d)"
                                    % (f, l, slot, name))
        # the held-out pairs must genuinely be absent from training
        for (l, slot, name) in [tuple(x) for x in d["held_out_pairs"]]:
            if (l, slot, name) in trained:
                problems.append("%s: held-out pair (%d,%d,%d) occurs in training" % (f, l, slot, name))
        if not d["train_layer_permutations"]:
            problems.append("%s: no training assignment" % f)
        # the original rule must be preserved wherever it was feasible
        if d["in_original_rule_subset"] and d["relaxed"]:
            problems.append("%s: an original-rule family was relaxed" % f)
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        builder = v3.BuilderV2(ROOT)
    grouped = collections.defaultdict(list)
    for s in builder.train:
        grouped[s["family_id"]].append(s)
    if len(grouped) != 16 or any(len(rs) != 256 for rs in grouped.values()):
        raise ValueError("expected 16 families x 256 numeric training parents")

    fams = {}
    for f, rs in sorted(grouped.items()):
        fams[f] = build(builder, f, sorted(rs, key=lambda r: r["id"])[0])

    print("%-9s %-14s %-12s %6s %7s %6s  %s"
          % ("family", "layers", "held out", "train", "moved", "full", "note"))
    for f, d in sorted(fams.items()):
        if not d.get("feasible"):
            print("%-9s %-14s %-12s %6s %7s %6s  INFEASIBLE" % (f, d["layer_sizes"], "-", "-", "-", "-"))
            continue
        print("%-9s %-14s %-12s %6d %6.0f%% %6s  %s"
              % (f, d["layer_sizes"], str(d["held_out_layers"]),
                 len(d["train_layer_permutations"]), 100 * d["moved_fraction"],
                 "yes" if d["supports_full_contrast"] else "no",
                 "relaxed" if d["relaxed"] else "original rule"))

    feasible = [d for d in fams.values() if d.get("feasible")]
    full = [d for d in feasible if d["supports_full_contrast"]]
    relaxed = [d for d in feasible if d["relaxed"]]
    print()
    print("trainable            : %d of 16" % len(feasible))
    print("full contrast        : %d of 16   <- primary reading" % len(full))
    print("relaxed families     : %d  (%s)"
          % (len(relaxed), ", ".join(sorted(d["family_id"] for d in relaxed)) or "none"))
    print("original-rule subset : %d  (secondary analysis, registered)"
          % sum(1 for d in feasible if d["in_original_rule_subset"]))
    print("moved fraction       : %.0f%% in the %d unrelaxed, %s in the relaxed"
          % (100.0, len(feasible) - len(relaxed),
             ", ".join("%s %.0f%%" % (d["family_id"], 100 * d["moved_fraction"])
                       for d in sorted(relaxed, key=lambda x: x["family_id"]))))

    problems = audit(fams)
    print()
    if problems:
        print("AUDIT FAILED (%d):" % len(problems))
        for p in problems[:20]:
            print("   -", p)
    else:
        print("AUDIT PASSED: no training assignment contains a held-out pair; every held-out pair")
        print("   is absent from training; G2_trained_pairs uses trained pairs only; every")
        print("   held-out assignment is an effective surface; no original-rule family was relaxed.")

    if args.out and not args.report_only:
        args.out.mkdir(parents=True, exist_ok=True)
        plan = {"protocol": PROTOCOL, "salt": SALT,
                "rule": "maximal feasible layer subset; see AMENDMENT_ROLEWISE_20261202.md",
                "selection_uses_model_results": False,
                "design": "DESIGN_ROLEWISE_4SCALE.json",
                "max_train_assignments": MAX_TRAIN,
                "secondary_analysis_families": ORIGINAL_FULL,
                "families": fams, "audit_problems": problems}
        path = args.out / "rolewise_name_plan.json"
        path.write_text(json.dumps(plan, indent=1, sort_keys=True), encoding="utf-8")
        print("\nwrote %s" % path)
        print("plan sha256: %s" % sc.digest(plan))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
