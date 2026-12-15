"""Build the role-wise family surface plan, so the frozen renderer can compile the rows unchanged.

Steps 2 and 3 of the three that remained. The point is to write a *plan*, not a new renderer: the
v3 compiler already reads `plan["families"][fam]["names"][ni]["layer_permutations"]` through
`spec()` and renders with `make_row`. Give it a plan whose name entries are the assignments
`compile_rolewise.py` chose, and every template, parent, number, premise order, frequency level,
schedule, rotation and order seed stays exactly as in the main iGSM data -- which is what the
design requires.

Why v3 and not v1. `surface_compile.py` (v1) hard-codes `name_index not in range(4)`: its plan has
four name entries per family. Role-wise needs up to nine (eight training assignments plus the
held-out one). v3 already widened this to `range(len(fp["names"]))` for its "wide" arm, so the
role-wise plan is a v3-shaped plan and v3's `spec` accepts it. Nothing in either compiler is
edited.

What the plan records, beyond what v3 needs to render:

    role            "train", "G2_trained_pairs" or "G2_heldout_pairs" for every name entry, so
                    the audit can read the split off the compiled rows
    rolewise        the held-out assignment, the pairs of H, and whether the family supports the
                    full contrast -- the facts the paper reports twice over

Gold solutions. v3's `gold()` renders the official solution and `build()` re-derives and compares
it; a row that does not round-trip raises rather than being written. This script records, per
family, that the renderer is the one that performs that check, and `--verify` renders every
chosen assignment once and records the verdict per row, which is what `audit_rolewise.py` looks
for before it will pass.

Usage (on a host with the frozen tree):
  python3 build_rolewise_plan.py --root <project root> \
      --assignments rolewise_assignments.json --out rolewise_family_plan.json [--verify]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

PROTOCOL = "RR-rolewise-v1"
SALT = "rolewise-v1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--assignments", required=True, help="output of compile_rolewise.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", action="store_true",
                    help="render every chosen assignment and record the gold verdict")
    a = ap.parse_args()

    v1_code = os.path.join(a.root, "scripts", "rr_surface_v1_20261020")
    v1_data = os.path.join(a.root, "data", "rr_surface_v1")
    sys.path.insert(0, v1_code)
    import surface_compile as sc  # noqa: E402

    base_plan = json.load(open(os.path.join(v1_data, "family_surface_plan.json")))
    chosen = {x["family"]: x for x in json.load(open(a.assignments)) if "error" not in x}
    print("{} families chosen, {} in the frozen plan".format(len(chosen), len(base_plan["families"])))

    plan = copy.deepcopy(base_plan)
    plan["protocol"] = PROTOCOL
    plan["salt"] = SALT
    plan["derived_from"] = {"plan": "rr_surface_v1 family_surface_plan.json",
                            "protocol": base_plan.get("protocol")}
    plan["selection_uses_model_results"] = False
    plan["rolewise_rule"] = (
        "Per family one permutation per layer is fixed by a hash of (family, layer, "
        "'rolewise-v1'); H is the set of its role-name pairs. Training assignments share no pair "
        "with H. G2_heldout_pairs is that assignment; G2_trained_pairs is an assignment that is "
        "not trained but whose every pair is, where the family admits one.")
    # the v1 index lists no longer describe this plan
    for k in ("train_name_indices", "heldout_name_indices"):
        plan.pop(k, None)

    builder = None
    if a.verify:
        builder = sc.JointSurfaceBuilder(a.root, base_plan)

    rendered_ok = rendered_fail = 0
    for fid, f in sorted(plan["families"].items()):
        if fid not in chosen:
            print("  {}: not in the assignment file; left out".format(fid))
            continue
        pick = chosen[fid]
        entries = []
        for i, perm in enumerate(pick["train"]):
            entries.append({"index": i, "role": "train", "layer_permutations": perm})
        entries.append({"index": len(entries), "role": "G2_trained_pairs",
                        "layer_permutations": pick["G2_trained_pairs"]})
        entries.append({"index": len(entries), "role": "G2_heldout_pairs",
                        "layer_permutations": pick["G2_heldout_pairs"]})

        if a.verify:
            source = None
            raw = getattr(builder, "raw", {})
            for s in (raw.values() if isinstance(raw, dict) else raw):
                if s.get("family_id") == fid:
                    source = s
                    break
            if source is None:
                print("  {}: no source problem; cannot verify".format(fid))
            else:
                p = builder.base(source)
                order = [list(t) for t in p.problem_order if t[0] == 0]
                for e in entries:
                    try:
                        q = sc.transform(builder.h, p, e["layer_permutations"], order)
                        text, official = builder.render(q, source)
                        e["effective_mapping_sha256"] = sc.effective_name_signature(p, q)
                        e["full_mapping_sha256"] = sc.digest({"family_id": fid, "N": q.N})
                        e["gold_official"] = bool(official)
                        e["official_check"] = bool(text) and bool(official)
                        rendered_ok += 1
                    except Exception as exc:
                        e["official_check"] = False
                        e["render_error"] = "{}: {}".format(type(exc).__name__, exc)
                        rendered_fail += 1

        f["names"] = entries
        f["rolewise"] = {
            "held_out_assignment": pick["G2_heldout_pairs"],
            "supports_full_contrast": pick["supports_full_contrast"],
            "n_admissible": pick["n_admissible"],
            "n_train": pick["n_train"],
            "trained_panel_is_a_training_assignment": pick["trained_panel_is_a_training_assignment"],
        }
        f.pop("heldout_rule", None)
        print("  {:10s} {:2d} train + 2 panels, full contrast: {}".format(
            fid, pick["n_train"], pick["supports_full_contrast"]))

    plan["plan_sha256"] = sc.digest(plan)
    json.dump(plan, open(a.out, "w"), indent=1)
    full = sum(1 for f in plan["families"].values()
               if f.get("rolewise", {}).get("supports_full_contrast"))
    print()
    print("written to {}".format(a.out))
    print("  families: {}, supporting the full contrast: {}".format(len(chosen), full))
    if a.verify:
        print("  rendered: {} ok, {} failed".format(rendered_ok, rendered_fail))
    else:
        print("  not verified: rerun with --verify so the audit can confirm the golds")
    return 1 if rendered_fail else 0


if __name__ == "__main__":
    sys.exit(main())
