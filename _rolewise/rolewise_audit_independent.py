"""Independent audit of the compiled role-wise data, from the rendered rows.

The compiler has its own audit, but that one reasons over plan indices -- it trusts the plan to
describe what was rendered. This re-derives the property that the whole experiment rests on from
the compiled artefacts themselves:

  for every held-out layer, the name that occupies a role in G2_heldout_pairs must NEVER occupy
  that role in any training row of the same family

It recovers the name-to-role assignment from each row's own `transformation` block, which is the
record the evaluator and the trainer both read, and cross-checks it against the effective mapping
signature. It also re-runs the official validator on a sample of gold solutions in every panel, so
"the gold passes the official check" is verified by this script and not only asserted by the
compiler.

Usage: python rolewise_audit_independent.py <data dir> [--sample N]
Exit status is non-zero if any check fails.
"""
import argparse
import collections
import contextlib
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path("/research/nfs_liu_1736/wang.21020/Muon_reasoning")
V3_CODE = ROOT / "scripts/rr_surface_v3_20261021"

os.environ.update(CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.append(str(V3_CODE))
with contextlib.redirect_stdout(io.StringIO()):
    import surface_compile_v3 as v3
from surface_compile_v3 import BuilderV2  # noqa: E402

sc = v3.sc


def rows_of(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def pairs_of(perms, layers=None):
    """The (layer, slot, name) pairs of an assignment, optionally restricted to some layers."""
    out = set()
    for l, perm in enumerate(perms):
        if layers is not None and l not in layers:
            continue
        for slot, name in enumerate(perm):
            out.add((l, slot, name))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--sample", type=int, default=24, help="gold rows re-validated per panel")
    args = ap.parse_args()

    plan = json.loads((args.data / "family_surface_plan.json").read_text(encoding="utf-8"))
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    train = rows_of(args.data / "train.jsonl")
    panels = {k: rows_of(args.data / ("probe_%s.jsonl" % k))
              for k in ("M", "G1", "G2_trained_pairs", "G2_heldout_pairs")}

    problems = []

    # --- file integrity, independently recomputed
    import hashlib
    for key, meta in manifest["files"].items():
        p = args.data / meta["path"]
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != meta["sha256"]:
            problems.append("%s: sha256 differs from the manifest" % meta["path"])

    # --- the core property, from each row's own transformation block
    train_pairs = collections.defaultdict(set)      # family -> pairs ever seen in training
    train_sigs = collections.defaultdict(set)
    for r in train:
        perms = r["transformation"]["layer_permutations"]
        train_pairs[r["family_id"]] |= pairs_of(perms)
        train_sigs[r["family_id"]].add(r["name_mapping_sha256"])
        fp = plan["families"][r["family_id"]]
        if r["transformation"]["name_index"] not in fp["train_name_indices"]:
            problems.append("training row %s is not on a training assignment" % r["id"])

    moved_check = {}
    for r in panels["G2_heldout_pairs"]:
        f = r["family_id"]
        fp = plan["families"][f]
        S = set(fp["held_out_layers"])
        perms = r["transformation"]["layer_permutations"]
        held = pairs_of(perms, S)
        overlap = held & train_pairs[f]
        if overlap:
            problems.append("%s: G2_heldout row %s reuses role-name pair(s) seen in training: %s"
                            % (f, r["id"], sorted(overlap)[:3]))
        if r["name_mapping_sha256"] in train_sigs[f]:
            problems.append("%s: G2_heldout row %s renders a surface seen in training" % (f, r["id"]))
        # the recorded dilution must equal the share of names actually in held-out layers
        sizes = fp["layer_sizes"] if "layer_sizes" in fp else [len(x) for x in fp["surface_schema"]["N"]]
        want = sum(sizes[l] for l in S) / sum(sizes)
        if abs(r.get("moved_fraction", -1) - want) > 1e-9:
            problems.append("%s: moved_fraction %s does not match the held-out layers"
                            % (f, r.get("moved_fraction")))
        moved_check[f] = want

    for r in panels["G2_trained_pairs"]:
        f = r["family_id"]
        perms = r["transformation"]["layer_permutations"]
        untrained = pairs_of(perms) - train_pairs[f]
        if untrained:
            problems.append("%s: G2_trained row %s uses untrained pair(s) %s"
                            % (f, r["id"], sorted(untrained)[:3]))

    # --- the three panels must differ only in the name assignment
    by = {k: {r["parent_id"]: r for r in panels[k]} for k in ("G1", "G2_trained_pairs", "G2_heldout_pairs")}
    if set(by["G1"]) != set(by["G2_trained_pairs"]) or set(by["G1"]) != set(by["G2_heldout_pairs"]):
        problems.append("the three panels do not cover the same parents")
    for pid, g1 in by["G1"].items():
        for k in ("G2_trained_pairs", "G2_heldout_pairs"):
            other = by[k].get(pid)
            if other is None:
                continue
            if other["answer"] != g1["answer"]:
                problems.append("%s: %s changes the answer" % (pid, k))
            if other["order_index"] != g1["order_index"]:
                problems.append("%s: %s changes the premise order" % (pid, k))
            if other["mathematical_invariant_sha256"] != g1["mathematical_invariant_sha256"]:
                problems.append("%s: %s changes the mathematical instance" % (pid, k))

    # in a full-contrast family all three surfaces must be distinct
    full = set(manifest["full_contrast_families"])
    for pid, g1 in by["G1"].items():
        if g1["family_id"] not in full:
            continue
        texts = {g1["problem"], by["G2_trained_pairs"][pid]["problem"], by["G2_heldout_pairs"][pid]["problem"]}
        if len(texts) != 3:
            problems.append("%s: a full-contrast family has duplicate panel surfaces" % pid)

    # --- re-run the official validator on a sample of every panel
    with contextlib.redirect_stdout(io.StringIO()):
        builder = BuilderV2(ROOT, plan)
    checked = 0
    with contextlib.redirect_stdout(io.StringIO()):
        for key, part in list(panels.items()) + [("train", train)]:
            step = max(1, len(part) // args.sample)
            for r in part[::step][:args.sample]:
                source = r["source_record"]
                p = builder.base(source)
                spec = r["transformation"]
                q = sc.transform(builder.h, p, spec["layer_permutations"],
                                 spec["absolute_premise_parameter_order"])
                if int(q.ans) != r["answer"]:
                    problems.append("%s: re-rendered answer differs" % r["id"])
                ok, _, _ = builder.true_correct(" " + r["solution"], q)
                if not ok:
                    problems.append("%s: official validator rejects the stored gold" % r["id"])
                checked += 1

    print("rows: train %d, M %d, G1 %d, G2_trained %d, G2_heldout %d"
          % (len(train), len(panels["M"]), len(panels["G1"]),
             len(panels["G2_trained_pairs"]), len(panels["G2_heldout_pairs"])))
    print("gold re-validated with the official checker: %d rows" % checked)
    print("moved fraction by family:")
    for f in sorted(moved_check):
        print("   %-9s %.2f%s" % (f, moved_check[f],
                                  "" if moved_check[f] == 1.0 else "   <- relaxed"))
    print()
    if problems:
        print("INDEPENDENT AUDIT FAILED (%d):" % len(problems))
        for p in problems[:25]:
            print("   -", p)
        return 1
    print("INDEPENDENT AUDIT PASSED")
    print("  no role-name pair held out in G2_heldout_pairs occurs in any training row")
    print("  G2_trained_pairs uses only pairs that occur in training")
    print("  the three panels share parent, answer, premise order and mathematical instance")
    print("  every sampled gold passes the official validator")
    print("  every file matches its manifest sha256")
    return 0


if __name__ == "__main__":
    sys.exit(main())
