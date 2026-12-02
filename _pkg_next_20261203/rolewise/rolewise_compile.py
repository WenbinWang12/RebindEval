"""Compile the role-wise iGSM data: new training rows, three probe panels, E1 schedules.

Why this cannot reuse the E1 data. `compile_e1.py` takes the audited RR-surface-v3 SC training rows
byte-identically and only adds schedules and probes. Those rows carry the SC name assignments,
which cover 75-100% of every family's role-name pairs -- precisely the property the role-wise arm
exists to remove. So the training rows must be compiled afresh, from the role-wise name plan, while
everything else follows the main iGSM experiment: the same parents, numbers, premise orders,
frequency levels, rotations, order seeds, four-variants-per-parent design and probe construction.

Panels, per DESIGN_ROLEWISE_4SCALE.json:
  M                  training parents on their own trained variant (prompt identical to training)
  G1                 held-out dev parents on a TRAINING assignment
  G2_trained_pairs   the same parents and premise order, on an assignment of trained pairs only
  G2_heldout_pairs   the same parents and premise order, on h -- every pair unseen

G1, G2_trained and G2_heldout differ in the name assignment and in nothing else, which is what
makes the contrast D = G2_trained - G2_heldout a within-model comparison.

Every row goes through `BuilderV2.build`, which re-renders it and runs the official validator on
the gold solution, so a row that compiles is a row the evaluator accepts. The row-level audit then
re-checks the hold-out property on the compiled rows themselves, not just on the plan.

Usage: python rolewise_compile.py --plan <rolewise_name_plan.json> --out <dir> [--families N]
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import contextlib
import copy
import hashlib
import io
import json
import multiprocessing
import os
import random
import sys
from pathlib import Path

ROOT = Path("/research/nfs_liu_1736/wang.21020/Muon_reasoning")
V3_CODE = ROOT / "scripts/rr_surface_v3_20261021"
SC_DATA = ROOT / "data/rr_surface_v3_SC_o20261022"

os.environ.update(CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.append(str(V3_CODE))
with contextlib.redirect_stdout(io.StringIO()):
    import surface_compile_v3 as v3
from surface_compile_v3 import BuilderV2, make_row, rows_of  # noqa: E402

sc = v3.sc
PROTOCOL = "RR-rolewise-v1"
ARM = "RW"
# The main iGSM experiment is E1s (data/rr_surface_v4_E1s), whose manifest records these levels
# and 682 steps of 64; DESIGN_ROLEWISE_4SCALE.json names the same four. An earlier E1 variant
# (scripts/rr_surface_v4_e1_20261021) used 8192/2048/512/128 and gives 680 steps -- not this one.
LEVELS = (10240, 512, 128, 32)       # level index 0 = most frequent
SEEDS = (20261022, 20261021, 20261023)
M_PER_FAMILY, G1_PER_FAMILY = 16, 16

_W = None


def entry_for(builder, family, perms, p, original_order):
    """The plan entry for one assignment: the signatures make_row and build() check against."""
    q = sc.transform(builder.h, p, perms, original_order)
    return {"layer_permutations": perms,
            "effective_mapping_sha256": sc.effective_name_signature(p, q),
            "full_mapping_sha256": sc.digest({"family_id": family, "N": q.N})}


def build_plan(builder, rw, grouped):
    """The role-wise plan, in the shape make_row and BuilderV2.build already understand."""
    sc_plan = json.loads((SC_DATA / "family_surface_plan.json").read_text(encoding="utf-8"))
    plan = {"protocol": PROTOCOL, "arm": ARM, "symbol_scheme": sc_plan["symbol_scheme"],
            "coverage": "rolewise", "salt": rw["salt"],
            "selection_uses_model_results": False,
            "rolewise_rule": rw["rule"],
            "rolewise_plan_sha256": sc.digest(rw),
            "sc_plan_sha256": sc.digest(sc_plan),
            "families": {}, "parent_variants": {}}

    for family in sorted(sc_plan["families"]):
        fp = copy.deepcopy(sc_plan["families"][family])
        d = rw["families"][family]
        prototype = sorted(grouped[family], key=lambda s: s["id"])[0]
        p = builder.base(prototype)
        original_order = [list(t) for t in p.problem_order if t[0] == 0]

        names = []
        for perms in d["train_layer_permutations"]:
            names.append({"index": len(names), "role": "train", "added_in": "rolewise",
                          **entry_for(builder, family, perms, p, original_order)})
        n_train = len(names)
        names.append({"index": len(names), "role": "g2_trained_pairs", "added_in": "rolewise",
                      **entry_for(builder, family, d["g2_trained_pairs"], p, original_order)})
        names.append({"index": len(names), "role": "g2_heldout_pairs", "added_in": "rolewise",
                      **entry_for(builder, family, d["g2_heldout_pairs"], p, original_order)})

        fp["names"] = names
        fp["train_name_indices"] = list(range(n_train))
        fp["g2_trained_index"] = n_train
        fp["g2_heldout_index"] = n_train + 1
        fp["held_out_layers"] = d["held_out_layers"]
        fp["held_out_pairs"] = d["held_out_pairs"]
        fp["moved_fraction"] = d["moved_fraction"]
        fp["relaxed"] = d["relaxed"]
        fp["supports_full_contrast"] = d["supports_full_contrast"]
        fp["in_original_rule_subset"] = d["in_original_rule_subset"]
        # the premise orders are the main experiment's, unchanged
        fp.pop("heldout_name_indices", None)
        fp["heldout_order_indices"] = sc_plan["families"][family]["heldout_order_indices"]
        plan["families"][family] = fp

    # Four variants per training parent, as in the main experiment. With two or more training
    # assignments that is 2 names x 2 orders; a family with only one training assignment spends
    # its four variants on four premise orders instead, so every parent still has four.
    ranks = sc.hash_balanced_ranks(builder.train, "rolewise-variant-choice")
    for source in builder.train:
        fp = plan["families"][source["family_id"]]
        tni = fp["train_name_indices"]
        toi = fp["train_order_indices"]
        r = ranks[source["id"]]
        if len(tni) >= 2:
            a = tni[r % len(tni)]
            b = tni[(r + 1 + (r // len(tni)) % (len(tni) - 1)) % len(tni)]
            c = toi[(r // len(tni)) % len(toi)]
            dd = toi[(r // len(tni) + 1 + (r // (len(tni) * len(toi))) % (len(toi) - 1)) % len(toi)]
            variants = [[a, c], [a, dd], [b, c], [b, dd]]
        else:
            a = tni[0]
            picks = [toi[(r + k) % len(toi)] for k in range(4)]
            variants = [[a, o] for o in picks]
        plan["parent_variants"][source["id"]] = variants
    return plan


def worker_init(plan):
    global _W
    with contextlib.redirect_stdout(io.StringIO()):
        _W = BuilderV2(ROOT, plan)


def worker_family(family):
    rows = []
    with contextlib.redirect_stdout(io.StringIO()):
        srcs = sorted((s for s in _W.train if s["family_id"] == family), key=lambda s: s["id"])
        for source in srcs:
            for vi, (ni, oi) in enumerate(_W.plan["parent_variants"][source["id"]]):
                rows.append(make_row(_W, source, "train", "train", vi, ni, oi))
    return family, rows


def build_schedule(train_rows, sources, rotation, seed, offsets, parent_rank):
    by_parent = collections.defaultdict(dict)
    for r in train_rows:
        by_parent[r["parent_id"]][r["variant_id"]] = r
    slots, quotas = [], {}
    for family in sorted({s["family_id"] for s in sources}):
        fam = sorted((s for s in sources if s["family_id"] == family),
                     key=lambda s: parent_rank[s["id"]])
        tier = fam[0]["tier"]
        level = (tier + rotation) % 4
        exposures = LEVELS[level]
        quotas[family] = {"tier": tier, "level": level, "exposures": exposures}
        if exposures < 256:
            slots.extend((s["id"], level, exposures) for s in fam[:exposures])
        else:
            for s in fam:
                slots.extend((s["id"], level, exposures) for _ in range(exposures // 256))
    rng = random.Random(int(sc.digest(["rr-rolewise-order", rotation, seed])[:16], 16))
    rng.shuffle(slots)
    seen, events = collections.Counter(), []
    for position, (parent, level, exposures) in enumerate(slots):
        vi = (seen[parent] + offsets[parent]) % 4
        row = by_parent[parent][vi]
        events.append({"position": position, "id": row["id"], "parent_id": parent, "variant_id": vi,
                       "family_id": row["family_id"], "tier": row["tier"], "level": level,
                       "family_exposures": exposures, "parent_occurrence_index": seen[parent],
                       "name_mapping_sha256": row["name_mapping_sha256"],
                       "order_signature_sha256": row["order_signature_sha256"]})
        seen[parent] += 1
    if len(events) % 64:
        raise ValueError("event count must be a multiple of the global batch")
    return events, quotas


def audit_rows(plan, train_rows, probes):
    """Re-check the hold-out property on the COMPILED rows, not on the plan."""
    problems = []
    held = {f: {tuple(x) for x in fp["held_out_pairs"]} for f, fp in plan["families"].items()}
    train_sigs = collections.defaultdict(set)
    for r in train_rows:
        fp = plan["families"][r["family_id"]]
        ni = r["name_mapping_index"]
        if ni not in fp["train_name_indices"]:
            problems.append("training row %s uses a non-training assignment %d" % (r["id"], ni))
            continue
        perms = fp["names"][ni]["layer_permutations"]
        for l, perm in enumerate(perms):
            for slot, name in enumerate(perm):
                if (l, slot, name) in held[r["family_id"]]:
                    problems.append("training row %s contains held-out pair (%d,%d,%d)"
                                    % (r["id"], l, slot, name))
        train_sigs[r["family_id"]].add(r["name_mapping_sha256"])

    for r in probes["G2_heldout_pairs"]:
        fp = plan["families"][r["family_id"]]
        if r["name_mapping_index"] != fp["g2_heldout_index"]:
            problems.append("G2_heldout row %s is not on h" % r["id"])
        if r["name_mapping_sha256"] in train_sigs[r["family_id"]]:
            problems.append("G2_heldout row %s uses a surface seen in training" % r["id"])
    for r in probes["G2_trained_pairs"]:
        fp = plan["families"][r["family_id"]]
        if r["name_mapping_index"] != fp["g2_trained_index"]:
            problems.append("G2_trained row %s is not on the trained-pairs assignment" % r["id"])

    # the three panels must cover the same parents with the same premise order
    for key in ("G1", "G2_trained_pairs", "G2_heldout_pairs"):
        if key not in probes:
            problems.append("missing panel %s" % key)
    base = {(r["parent_id"], r["order_index"]) for r in probes["G1"]}
    for key in ("G2_trained_pairs", "G2_heldout_pairs"):
        other = {(r["parent_id"], r["order_index"]) for r in probes[key]}
        if other != base:
            problems.append("%s does not share G1's parents and premise order" % key)
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--families", type=int, default=0, help="smoke test: compile only the first N")
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)

    rw = json.loads(args.plan.read_text(encoding="utf-8"))
    if rw.get("audit_problems"):
        raise ValueError("the name plan did not pass its own audit")

    with contextlib.redirect_stdout(io.StringIO()):
        builder = BuilderV2(ROOT)
    grouped = collections.defaultdict(list)
    for s in builder.train:
        grouped[s["family_id"]].append(s)
    if len(grouped) != 16 or any(len(rs) != 256 for rs in grouped.values()):
        raise ValueError("expected 16 families x 256 numeric training parents")

    plan = build_plan(builder, rw, grouped)
    builder.set_plan(plan)
    print(json.dumps({"stage": "plan", "plan_sha256": builder.plan_sha,
                      "train_names_per_family": {f: len(fp["train_name_indices"])
                                                 for f, fp in plan["families"].items()}}), flush=True)

    families = sorted(grouped)
    if args.families:
        families = families[:args.families]

    train_rows = []
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=worker_init, initargs=(plan,)) as ex:
        for family, rows in ex.map(worker_family, families):
            train_rows.extend(rows)
            print(json.dumps({"family": family, "train_rows": len(rows)}), flush=True)
    train_rows.sort(key=lambda r: (r["parent_id"], r["variant_id"]))

    # probes
    parent_rank = sc.hash_balanced_ranks(builder.train, "rolewise-parent-subset")
    offsets = {k: v % 4 for k, v in sc.hash_balanced_ranks(builder.train, "variant-offset").items()}
    dev_ext = rows_of(SC_DATA / "dev_seen_ext.jsonl")
    ext_by_parent = {r["parent_id"]: r for r in dev_ext}
    excluded = {r["parent_id"] for r in rows_of(SC_DATA / "dev_seen.jsonl")}
    dev_rank = sc.hash_balanced_ranks(builder.dev, "rolewise-dev-probes")
    train_by_key = {(r["parent_id"], r["variant_id"]): r for r in train_rows}

    probes = {"M": [], "G1": [], "G2_trained_pairs": [], "G2_heldout_pairs": []}
    with contextlib.redirect_stdout(io.StringIO()):
        for family in families:
            fp = plan["families"][family]
            fam = sorted(grouped[family], key=lambda s: parent_rank[s["id"]])
            for source in fam[:M_PER_FAMILY]:
                vi = offsets[source["id"]] % 4
                ni, oi = plan["parent_variants"][source["id"]][vi]
                row = make_row(builder, source, "train", "train", vi, ni, oi)
                ref = train_by_key[source["id"], vi]
                if (row["prompt"], row["target"]) != (ref["prompt"], ref["target"]):
                    raise ValueError("M probe differs from its training row")
                row.update(probe="M", probe_unit="%s/m" % family)
                probes["M"].append(row)

            dev = sorted((s for s in builder.dev
                          if s["family_id"] == family and s["id"] not in excluded),
                         key=lambda s: dev_rank[s["id"]])
            if len(dev) < G1_PER_FAMILY:
                raise ValueError("%s: too few unused dev parents" % family)
            g1_sources = dev[:G1_PER_FAMILY]
            for source in g1_sources:
                oi = ext_by_parent[source["id"]]["order_index"]
                if oi not in fp["train_order_indices"]:
                    oi = fp["train_order_indices"][0]
                ni = fp["train_name_indices"][dev_rank[source["id"]] % len(fp["train_name_indices"])]
                for key, name_index, cond in (
                        ("G1", ni, "seen"),
                        ("G2_trained_pairs", fp["g2_trained_index"], "name"),
                        ("G2_heldout_pairs", fp["g2_heldout_index"], "name")):
                    row = make_row(builder, source, "dev", cond, 0, name_index, oi)
                    row["id"] = "%s-%s-n%d-o%d" % (row["id"], key, name_index, oi)
                    row.update(probe=key, probe_unit="%s/%s" % (family, key),
                               moved_fraction=fp["moved_fraction"],
                               held_out_layers=fp["held_out_layers"],
                               supports_full_contrast=fp["supports_full_contrast"],
                               in_original_rule_subset=fp["in_original_rule_subset"])
                    probes[key].append(row)

    for name, part in probes.items():
        if len({r["id"] for r in part}) != len(part):
            raise ValueError("duplicate %s probe ids" % name)

    problems = audit_rows(plan, train_rows, probes)
    print(json.dumps({"stage": "audit", "problems": len(problems),
                      "first": problems[:5]}), flush=True)
    if problems:
        raise ValueError("row-level audit failed with %d problems" % len(problems))

    args.out.mkdir(parents=True)
    (args.out / "schedules").mkdir()
    files = {}
    builder.h.save_jsonl(args.out / "train.jsonl", train_rows)
    files["train"] = {"path": "train.jsonl", "sha256": builder.h.file_sha(args.out / "train.jsonl"),
                      "rows": len(train_rows)}
    # The frozen evaluator (scripts/rr_surface_v4_e1s_20261021/surface_eval_e1.py) iterates over
    # exactly ("M", "G1", "G2") and aggregates each panel by `probe_unit`. So the two role-wise G2
    # panels ship as ONE probe_G2.jsonl distinguished by probe_unit -- the same shape E1s uses for
    # its several report maps -- and the evaluator needs no change. The split files are written too,
    # for analysis, but the campaign references probe_G2.
    emit = {"M": probes["M"], "G1": probes["G1"],
            "G2": probes["G2_trained_pairs"] + probes["G2_heldout_pairs"]}
    for r in emit["G2"]:
        r["probe"] = "G2"
    for name, part in list(emit.items()) + [(k, probes[k]) for k in
                                            ("G2_trained_pairs", "G2_heldout_pairs")]:
        fn = "probe_%s.jsonl" % name
        builder.h.save_jsonl(args.out / fn, part)
        files["probe_%s" % name] = {"path": fn, "sha256": builder.h.file_sha(args.out / fn),
                                    "rows": len(part)}
    schedule_meta = {}
    if not args.families:
        sources = builder.train
        for rotation in range(4):
            for seed in SEEDS:
                events, quotas = build_schedule(train_rows, sources, rotation, seed,
                                                offsets, parent_rank)
                fn = "schedules/schedule_k%d_s%d.jsonl" % (rotation, seed)
                builder.h.save_jsonl(args.out / fn, events)
                key = "schedule_k%d_s%d" % (rotation, seed)
                files[key] = {"path": fn, "sha256": builder.h.file_sha(args.out / fn),
                              "rows": len(events)}
                schedule_meta[key] = {"rotation": rotation, "seed": seed, "events": len(events),
                                      "steps": len(events) // 64, "quotas": quotas}
    builder.h.save_json(args.out / "family_surface_plan.json", plan)
    files["plan"] = {"path": "family_surface_plan.json",
                     "sha256": builder.h.file_sha(args.out / "family_surface_plan.json")}
    # surface_eval_e1.py rebuilds its BuilderV2 from `<data_root>/eval_plan.json` -- the same object
    # under the name the E1 compiler gives it. Written under both names rather than renamed, so the
    # audit scripts and the campaign keep reading `family_surface_plan.json`.
    builder.h.save_json(args.out / "eval_plan.json", plan)
    files["eval_plan"] = {"path": "eval_plan.json",
                          "sha256": builder.h.file_sha(args.out / "eval_plan.json")}
    assert files["eval_plan"]["sha256"] == files["plan"]["sha256"], "the two plan copies must agree"

    dev_path = ROOT / "data/rr_surface_v3_SC_o20261022/dev_seen.jsonl"
    manifest = {
        "protocol": PROTOCOL, "status": "pass", "arm": ARM,
        "levels": list(LEVELS), "seeds": list(SEEDS),
        # the fields surface_contract.validate_manifest re-derives the schedule from
        "train": {"path": str(args.out / "train.jsonl"),
                  "sha256": files["train"]["sha256"], "rows": len(train_rows),
                  "source": "compiled for RR-rolewise-v1; NOT the SC rows"},
        "dev": {"path": str(dev_path), "sha256": builder.h.file_sha(dev_path)},
        "parent_rank_purpose": "rolewise-parent-subset",
        "variant_offset_purpose": "variant-offset",
        "design": "DESIGN_ROLEWISE_4SCALE.json",
        "amendment": "AMENDMENT_ROLEWISE_20261202.md",
        "rolewise_name_plan_sha256": sc.digest(rw),
        "plan_sha256": builder.plan_sha,
        "families_compiled": len(families),
        "train_rows": len(train_rows),
        "probe_rows": {k: len(v) for k, v in probes.items()},
        "probe_units": {"G2_trained_pairs": "<family>/G2_trained_pairs",
                        "G2_heldout_pairs": "<family>/G2_heldout_pairs"},
        "evaluator_panels": ["M", "G1", "G2"],
        "moved_fraction": {f: plan["families"][f]["moved_fraction"] for f in families},
        "full_contrast_families": [f for f in families
                                   if plan["families"][f]["supports_full_contrast"]],
        "original_rule_subset": [f for f in families
                                 if plan["families"][f]["in_original_rule_subset"]],
        "all_probe_gold_official_verified": True,
        "no_training_row_contains_a_held_out_pair": True,
        "files": files, "schedules": schedule_meta,
        "compiler_sha256": builder.h.file_sha(Path(__file__)),
    }
    builder.h.save_json(args.out / "manifest.json", manifest)
    print(json.dumps({"status": "pass", "out": str(args.out),
                      "train_rows": len(train_rows),
                      "probe_rows": manifest["probe_rows"],
                      "steps": {k: v["steps"] for k, v in schedule_meta.items()}}), flush=True)


if __name__ == "__main__":
    main()
