"""Extract the assignments the surface construction actually offers, per family.

Step 1 of the three that remain. `compile_rolewise.py` filters candidates by the hold-out rule, but
off-host the only candidate set available was the full permutation product, which is wrong:
`name_candidates(problem, known)` permutes only names that are already familiar and respects each
layer's unique/non-unique grouping, so the real set is a subset.

This replays that walk on a host with the frozen v1 tree and writes a plan file for
`compile_rolewise.py --plan`. It only reads; nothing is written into any data directory.

Two things it copies from `make_family_plan` rather than reinventing:

  * the hash ordering `digest([SALT, family, "name", v])`, so the candidate order does not depend
    on the order `itertools` happened to yield;
  * the **effective-mapping de-duplication**. Different permutations can render the same surface;
    `make_family_plan` keeps one per `effective_name_signature` and drops the rest. A candidate set
    that ignored this would offer assignments that are not actually distinct, and the role-wise
    contrast would then compare a held-out assignment against a training assignment that renders
    identically.

A note on the two different hold-outs, because confusing them would invalidate the experiment.
The v1 plan already carries `heldout_name_indices` and a `heldout_rule` reading "Full effective
mapping and full absolute parameter sequence absent from all family training rows". That holds out
whole mappings, not pairs: measured on the frozen plan, more than half the role-name pairs of a v1
held-out mapping also occur in training, and in family q1_f0 all four of them do. Role-wise holds
out the **pairs**, which is the stronger condition and the distinction the experiment exists to
make. This script takes only the candidate assignments from v1, never its hold-out.

Usage (on a host with the frozen tree):
  python3 extract_candidates.py --root <project root> --out candidates.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="project root holding scripts/ and data/")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    v1_code = os.path.join(a.root, "scripts", "rr_surface_v1_20261020")
    v1_data = os.path.join(a.root, "data", "rr_surface_v1")
    for p in (v1_code, v1_data):
        if not os.path.isdir(p):
            raise SystemExit("not found: {}".format(p))
    sys.path.insert(0, v1_code)
    import surface_compile as sc  # noqa: E402

    plan = json.load(open(os.path.join(v1_data, "family_surface_plan.json")))
    if plan.get("selection_uses_model_results"):
        raise SystemExit("REFUSING: the frozen plan says its selection used model results")
    families = plan["families"]
    print("{} families, salt {!r}".format(len(families), plan.get("salt")))

    builder = sc.JointSurfaceBuilder(a.root, plan)
    # the frozen problem bank, keyed by family: whatever make_family_plan is given as `source`
    raw = getattr(builder, "raw", None)
    if raw is None:
        raise SystemExit("REFUSING: the builder exposes no problem bank; inspect its interface")

    out = []
    for fid, f in sorted(families.items()):
        source = None
        for s in (raw.values() if isinstance(raw, dict) else raw):
            if s.get("family_id") == fid or s.get("family") == fid:
                source = s
                break
        if source is None:
            print("  {}: no source problem in the bank".format(fid))
            continue

        p = builder.base(source)
        known = builder.seen_names(p, fid)
        if sorted(known) != f["seen_vocabulary"]:
            raise SystemExit("{}: familiar vocabulary differs from the frozen plan".format(fid))

        original_order = [list(t) for t in p.problem_order if t[0] == 0]
        identity = [list(range(len(names))) for names in p.N]
        ordered = sorted(sc.name_candidates(p, known),
                         key=lambda v: sc.digest([sc.SALT, fid, "name", v]))
        ordered = [identity] + [v for v in ordered if v != identity]

        cands, effective = [], set()
        for value in ordered:
            q = sc.transform(builder.h, p, value, original_order)
            sig = sc.effective_name_signature(p, q)
            if sig in effective:
                continue            # renders the same surface as one we already have
            effective.add(sig)
            cands.append([list(x) for x in value])

        # every assignment the frozen plan uses must be among them, or this is not a replay
        for entry in f["names"]:
            if [list(x) for x in entry["layer_permutations"]] not in cands:
                raise SystemExit("{}: frozen plan entry {} is not among the replayed candidates"
                                 .format(fid, entry["index"]))

        sizes = [len(names) for names in p.N]
        out.append({"family": fid, "layer_sizes": sizes, "candidates": cands,
                    "n_candidates": len(cands), "seen_vocabulary": f["seen_vocabulary"]})
        print("  {:10s} layers {:18s} {:4d} distinct candidates".format(
            fid, str(sizes), len(cands)))

    json.dump(out, open(a.out, "w"), indent=1)
    print("\nwritten to {} ({} families)".format(a.out, len(out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
