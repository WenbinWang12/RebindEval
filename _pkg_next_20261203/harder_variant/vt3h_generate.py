"""Compile one VarTrace-v3 coverage-controlled name-role world (CPU only, deterministic, refuses to overwrite).

VarTrace v2 (vt2_generate.py) varied name-role predictability, but its regimes also differed in which names a family's
training uses and which slot-name pairs of the G2 maps it shows. v3 holds both fixed and varies predictability only.
Families, templates, parents, orders, base/selection/report/swap maps, the shared probes (G1, G2, SW, S), the schedule
and every rng stream up to the training names are those of v2 (same world keying), so the shared probe files equal v2's.

Training rows of a family are put in exposure-priority order: occurrence index j = (v - variant offset) % 4, then the
schedule's parent rank (the rows a frequency level exposes are a prefix of this order: 32, 128, 512 or all 1024). Row
k of that order is a minor row when k % 4 == 3 and a major row otherwise, so exactly 3/4 of the exposures of every
level are major. Regime = (predictability) x (coverage):
  major rows   anchor - base map 0 (each map-0 name always in its own slot);
               perm   - a random permutation of base map 0's names, never map 0 itself or a probe map, giving no slot a
                        name of any G2 map in that slot (drawn with replacement);
  minor rows   cov    - a fresh map from the family's base names (no repeats, never a base/probe map), as v2 random;
               unc    - the same but giving no slot a name of any G2 map in that slot.
anchor_x and perm_x share the minor maps row for row, so the per-name token exposures and the G2 slot-name pair
exposures of every family are identical between them; they differ only in where map-0 names sit in major rows.
Every row stores its name map (slot -> name) as "name_map". Output: <out>/<regime>/ with one registered schedule
(rotation, order seed) per world.
"""
import argparse
import collections
import itertools
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vt_task  # noqa: E402
import vt_generate as v1  # noqa: E402
from vt_task import digest, instantiate, evaluate, render, solution_lines, closure, MOD  # noqa: E402

STUDY = "RR-vartrace-v3-coverage"
# --------------------------------------------------------------------------------------------------
# Derived generator (vt3h, 2026-12-03). Why, and what the one knob is.
#
# The v3 coverage variant is near ceiling from 300M up (Rebind 76-97% at the final step), so no
# optimizer difference has room to appear. --family-offset K shifts the family index set from
# range(16) to range(K, K+16). make_template derives its difficulty from that index alone --
# `depth = 2 + family // 4`, `shape = family % 4` -- so K=16 gives query depth 6..9 against the
# registered 2..5, over the same four shapes, with tier = family % 4 still cycling 0..3.
#
# Nothing else moves: minor rows still draw a fresh distinct map each row, the name pool per family
# is still the union over base maps, and role predictability -- the independent variable of the 2x2
# -- is untouched. So vt3_audit.py's invariants (256 distinct minor maps per family, minor maps
# identical between predictability siblings, G2 names all seen in training) all still hold.
#
# KNOB TRIED FIRST AND REJECTED. The plan named "a smaller pool of distinct minor maps" as the most
# direct lever. It was built and measured, and it fails on two counts, so it is not offered here:
#   * vt3_audit.py rejects every world with `regime_rule_minor_repeats: 16` -- the design requires
#     256 *distinct* minor maps per family, and a pool of P gives P.
#   * it confounds what Rebind measures. Shrinking the pool shrinks the names training ever sees
#     (names_exposed 18.6 / 26.0 / 36.1 at P=2/4/8), so G2's share of never-seen names rises from
#     0 to 0.64 / 0.47 / 0.24. Rebind would stop being a rebinding test and become partly an
#     unseen-token test -- the one thing the coverage arm exists to hold fixed.
# --------------------------------------------------------------------------------------------------
FAMILY_OFFSET = 0
REGIMES = ("anchor_cov", "perm_cov", "anchor_unc", "perm_unc")
SWAP_MAPS = 6
BASE_RNG = vt_task.rng_for


def use_world(world, redraw=0):
    """Key every vt_task draw by the world (world 0 = the v1 draws); returns the active rng_for."""
    prefix = ([f"world{world}"] if world else []) + ([f"redraw{redraw}"] if redraw else [])
    vt_task.rng_for = (lambda *key: BASE_RNG(*prefix, *key)) if prefix else BASE_RNG
    return vt_task.rng_for


def query_coefficients(tpl):
    """The query is affine in the constants mod 23; coefficient of every constant in its dependency closure."""
    zero = {i: 0 for i, s in enumerate(tpl["slots"]) if s["op"] in ("const", "addc")}
    base = evaluate(tpl, zero)[tpl["query"]]
    return {i: (evaluate(tpl, {**zero, i: 1})[tpl["query"]] - base) % MOD for i in closure(tpl) if i in zero}


def template(world, f):
    """v1 template rule; a template whose query does not depend on any constant (no counterfactual exists) is redrawn
    from a key extended by "redraw<k>" (never needed in world 0, which keeps the v1 templates)."""
    for k in range(100):
        use_world(world, k)
        tpl = vt_task.make_template(f)
        use_world(world)
        if any(query_coefficients(tpl).values()):
            assert world or not k
            return tpl, k
    raise RuntimeError("no non-degenerate template")


def swap_maps(base_maps, n, rng, avoid):
    """Permutations of base map 0 in which no slot holds a name it has in any base map (strict). When a small family
    has fewer than SWAP_MAPS strict ones, the rest are derangements of base map 0 (no slot keeps its base-0 name) with
    the fewest slot-name pairs seen in a base map (ties by digest). Returns (maps, number of strict maps)."""
    forbidden = [{m[s] for m in base_maps} for s in range(n)]
    found = []
    for _ in range(200000):
        cand = rng.sample(base_maps[0], n)
        if any(cand[s] in forbidden[s] for s in range(n)) or tuple(cand) in avoid:
            continue
        avoid.add(tuple(cand))
        found.append(cand)
        if len(found) == SWAP_MAPS:
            return found, len(found)
    strict = len(found)
    if n > 8:
        raise RuntimeError("no strict swap maps")
    rest = sorted((list(c) for c in itertools.permutations(base_maps[0])
                   if all(c[s] != base_maps[0][s] for s in range(n)) and c not in avoid),
                  key=lambda c: (sum(c[s] in forbidden[s] for s in range(n)), digest(c)))
    if strict + len(rest) < SWAP_MAPS:
        raise RuntimeError("not enough derangements of base map 0")
    for c in rest[:SWAP_MAPS - strict]:
        avoid.add(tuple(c))
        found.append(c)
    return found, strict


def stability(rows):
    """Name-role stability of the distinct training rows of one family: occurrence-weighted share of a name's
    occurrences in its most frequent slot, and the share of names that ever hold more than one slot."""
    slots = collections.defaultdict(collections.Counter)
    for r in rows:
        for s, x in enumerate(r["name_map"]):
            slots[x][s] += 1
    total = sum(sum(c.values()) for c in slots.values())
    return {"names": len(slots), "role_predictability": sum(max(c.values()) for c in slots.values()) / total,
            "multi_role_names": sum(len(c) > 1 for c in slots.values()) / len(slots)}


def draw(rng, names, n, avoid, bad_pairs, distinct):
    """A map of n names from `names` that is not in `avoid` and gives no slot s a name x with (s, x) in bad_pairs."""
    for _ in range(200000):
        m = rng.sample(names, n)
        if tuple(m) in avoid or any((s, x) in bad_pairs for s, x in enumerate(m)):
            continue
        if distinct:
            avoid.add(tuple(m))
        return m
    raise RuntimeError("no admissible map")


def priority_order(ids, var_off, parent_rank):
    """Training rows (parent, variant) in exposure-priority order: occurrence index, then schedule parent rank."""
    return sorted(((p, v) for p in ids for v in range(4)), key=lambda pv: ((pv[1] - var_off[pv[0]]) % 4, parent_rank[pv[0]]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--rotation", type=int, required=True)
    ap.add_argument("--seed", type=int, default=20261022)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--family-offset", type=int, default=0,
                    help="shift the family index set to range(K, K+16); K=0 is the registered v3 "
                         "variant (depth 2-5), K=16 is the harder variant (depth 6-9)")
    args = ap.parse_args()
    global FAMILY_OFFSET
    FAMILY_OFFSET = args.family_offset
    if FAMILY_OFFSET % 4:
        raise SystemExit("--family-offset must be a multiple of 4 so that tier = family %% 4 still "
                         "cycles 0..3 across the 16 families")
    if args.out.exists():
        raise FileExistsError(args.out)
    rng_for = use_world(args.world)
    pool = vt_task.name_pool()
    fams, parents = {}, {}
    for f in range(FAMILY_OFFSET, FAMILY_OFFSET + v1.FAMILIES):
        fid = f"vt{f:02d}"
        tpl, redraws = template(args.world, f)
        n = len(tpl["slots"])
        rng = rng_for("surfaces", f)
        base = [rng.sample(pool, n) for _ in range(v1.TRAIN_MAPS)]
        fam_names = sorted({x for m in base for x in m})
        taken = {tuple(m) for m in base}
        select, report = [], []
        for bucket, count in ((select, v1.SELECT_MAPS), (report, v1.REPORT_MAPS)):
            for _ in range(count):
                m = v1.heldout_map(base, fam_names, n, rng, taken)
                taken.add(tuple(m))
                bucket.append(m)
        orders = []
        while len(orders) < v1.TRAIN_ORDERS + v1.SELECT_ORDERS:
            o = list(range(n))
            rng.shuffle(o)
            if o not in orders:
                orders.append(o)
        swaps, strict = swap_maps(base, n, rng_for("swap", f), taken)
        prng = rng_for("parents", f)
        seen_consts, fam_parents = set(), []
        while len(fam_parents) < v1.TRAIN_PARENTS + v1.DEV_PARENTS:
            c = instantiate(tpl, prng)
            key = tuple(sorted(c.items()))
            if key in seen_consts:
                continue
            seen_consts.add(key)
            fam_parents.append(c)
        ids = [f"{fid}-p{i:03d}" for i in range(v1.TRAIN_PARENTS + v1.DEV_PARENTS)]
        for pid, c in zip(ids, fam_parents):
            parents[pid] = {"family_id": fid, "consts": {str(k): v for k, v in c.items()},
                            "split": "train" if int(pid[-3:]) < v1.TRAIN_PARENTS else "dev"}
        fams[fid] = {"f": f, "template": tpl, "n": n, "base": base, "names": fam_names, "select": select,
                     "report": report, "orders": orders, "swaps": swaps, "swap_strict": strict, "ids": ids,
                     "taken": taken, "redraws": redraws,
                     "zero_coefficient_constants": sum(not a for a in query_coefficients(tpl).values())}

    def make(fid, pid, name_map, order, **meta):
        fp = fams[fid]
        tpl = fp["template"]
        c = {int(k): v for k, v in parents[pid]["consts"].items()}
        prompt, target, answer = render(tpl, c, name_map, order)
        sol, vals = solution_lines(tpl, c, name_map)
        return {"prompt": prompt, "target": target, "answer": answer, "family_id": fid, "parent_id": pid,
                "tier": fp["f"] % 4, "depth": tpl["depth"], "shape": tpl["shape"],
                "name_mapping_sha256": digest(name_map), "order_signature_sha256": digest(order),
                "gold_lines": [[name_map[i], line, vals[i]] for i, line in sol],
                "all_values": {name_map[i]: v for i, v in enumerate(vals)}, "name_map": list(name_map), **meta}

    # probes shared by every regime of this world
    shared = {k: [] for k in ("G1", "G2", "SW", "S")}
    for fid, fp in fams.items():
        dev = fp["ids"][v1.TRAIN_PARENTS:]
        for i, pid in enumerate(dev[:16]):
            oi = (i * 3) % v1.TRAIN_ORDERS
            r = make(fid, pid, fp["base"][0], fp["orders"][oi], variant_id=0, name_mapping_index=0, order_index=oi,
                     condition="base0", probe="G1", probe_unit=f"{fid}/g1")
            r["id"] = f"{pid}-g1"
            shared["G1"].append(r)
            for probe, maps, first in (("G2", fp["report"], v1.TRAIN_MAPS + v1.SELECT_MAPS),
                                       ("SW", fp["swaps"], v1.TRAIN_MAPS + v1.SELECT_MAPS + v1.REPORT_MAPS)):
                for k, m in enumerate(maps):
                    if (i // 8) != (k % 2):
                        continue
                    tag = "n" if probe == "G2" else "w"
                    r = make(fid, pid, m, fp["orders"][oi], variant_id=0, name_mapping_index=first + k,
                             order_index=oi, condition="name" if probe == "G2" else "swap", probe=probe,
                             probe_unit=f"{fid}/{tag}{k}")
                    r["id"] = f"{pid}-{tag}{k}-o{oi}"
                    shared[probe].append(r)
        for i, pid in enumerate(dev[16:32]):
            k = i % v1.SELECT_MAPS
            for cond, oi in (("namex", (i * 3) % v1.TRAIN_ORDERS), ("bothx", v1.TRAIN_ORDERS + (i % v1.SELECT_ORDERS))):
                r = make(fid, pid, fp["select"][k], fp["orders"][oi], variant_id=0, name_mapping_index=v1.TRAIN_MAPS + k,
                         order_index=oi, condition=cond, selection_condition=cond, probe="S", probe_unit=f"{fid}/s{k}")
                r["id"] = f"{pid}-s{k}-{cond}"
                shared["S"].append(r)
    probe_maps = {fid: fp["taken"] | {tuple(m) for m in fp["swaps"]} for fid, fp in fams.items()}
    # name maps of every training row (and the 4 monitor rows, continuing the order) for each arm, before any regime
    # is written, so anchor_x and perm_x share minor maps and every arm's draws are independent of the others
    all_train = sorted(p for fp in fams.values() for p in fp["ids"][:v1.TRAIN_PARENTS])
    var_off0 = {p: r % 4 for p, r in v1.hash_rank(all_train, "vt-variant-offset").items()}
    rank0 = {}
    for fid in fams:
        rank0.update(v1.hash_rank([p for p in all_train if p.startswith(fid)], f"vt-parent-subset-{fid}"))
    for fid, fp in fams.items():
        n, base0 = fp["n"], fp["base"][0]
        g2 = {(s, m[s]) for m in fp["report"] for s in range(n)}
        assert not any((s, x) in g2 for s, x in enumerate(base0))
        order = priority_order(fp["ids"][:v1.TRAIN_PARENTS], var_off0, rank0) + [("mon", i) for i in range(4)]
        minor_src = {"cov": (rng_for("v3-minor-cov", fp["f"]), set(probe_maps[fid]), set()),
                     "unc": (rng_for("v3-minor-unc", fp["f"]), set(probe_maps[fid]), g2)}
        prng = rng_for("v3-perm", fp["f"])
        perm_avoid = set(probe_maps[fid])
        arms = {"anchor": {}, "perm": {}, "cov": {}, "unc": {}}
        for k, key in enumerate(order):
            if k % 4 != 3:
                arms["anchor"][key] = list(base0)
                arms["perm"][key] = draw(prng, base0, n, perm_avoid, g2, distinct=False)
            else:
                for arm, (rng, avoid, bad) in minor_src.items():
                    arms[arm][key] = draw(rng, fp["names"], n, avoid, bad, distinct=True)
        fp["arms"], fp["g2_pairs"] = arms, sorted(g2)

    args.out.mkdir(parents=True)
    summary = {}
    for regime in REGIMES:
        pred, cov = regime.split("_")
        out = args.out / regime
        (out / "schedules").mkdir(parents=True)
        rows_train, dev_monitor, stab = [], [], {}
        for fid, fp in fams.items():
            ids = fp["ids"]
            pick = lambda key: fp["arms"][pred][key] if key in fp["arms"][pred] else fp["arms"][cov][key]
            offs2 = v1.hash_rank(ids[:v1.TRAIN_PARENTS], f"vt-order-offset-{fid}")
            fam_rows = []
            for pid in ids[:v1.TRAIN_PARENTS]:
                for v in range(4):
                    oi = (offs2[pid] + 3 * v) % v1.TRAIN_ORDERS
                    m = pick((pid, v))
                    r = make(fid, pid, m, fp["orders"][oi], variant_id=v, name_mapping_index=0 if m == fp["base"][0] else -1,
                             order_index=oi, condition="train")
                    r["id"] = f"{pid}-v{v}"
                    fam_rows.append(r)
            rows_train.extend(fam_rows)
            stab[fid] = stability(fam_rows)
            for i, pid in enumerate(ids[v1.TRAIN_PARENTS + 32:v1.TRAIN_PARENTS + 36]):
                oi = (i * 5) % v1.TRAIN_ORDERS
                m = pick(("mon", i))
                r = make(fid, pid, m, fp["orders"][oi], variant_id=0, name_mapping_index=0 if m == fp["base"][0] else -1,
                         order_index=oi, condition="seen")
                r["id"] = f"{pid}-mon"
                dev_monitor.append(r)
        by_key = {(r["parent_id"], r["variant_id"]): r for r in rows_train}
        train_ids = sorted({r["parent_id"] for r in rows_train})
        parent_rank = {}
        for fid in fams:
            parent_rank.update(v1.hash_rank([p for p in train_ids if p.startswith(fid)], f"vt-parent-subset-{fid}"))
        var_off = {p: r % 4 for p, r in v1.hash_rank(train_ids, "vt-variant-offset").items()}
        assert train_ids == all_train and parent_rank == rank0 and var_off == var_off0
        probes = {"M": [], "CF": [], **shared}
        for fid, fp in fams.items():
            tpl = fp["template"]
            fam = sorted((p for p in train_ids if p.startswith(fid)), key=lambda p: parent_rank[p])
            for pid in fam[:16]:
                ref = by_key[pid, var_off[pid]]
                probes["M"].append({**ref, "probe": "M", "probe_unit": f"{fid}/m", "id": ref["id"] + "-m",
                                    "condition": "train"})
                c = {int(k): v for k, v in parents[pid]["consts"].items()}
                vals = evaluate(tpl, c)
                need = [i for i in closure(tpl) if i in c]
                crng = rng_for("cf", pid)
                for _ in range(1000):
                    slot = crng.choice(need)
                    new = dict(c)
                    new[slot] = crng.randrange(MOD) if tpl["slots"][slot]["op"] == "const" else crng.randrange(1, MOD)
                    if new[slot] != c[slot] and evaluate(tpl, new)[tpl["query"]] != vals[tpl["query"]]:
                        break
                else:
                    raise RuntimeError(f"no counterfactual for {pid}")
                name_map, order = ref["name_map"], fp["orders"][ref["order_index"]]
                prompt, target, answer = render(tpl, new, name_map, order)
                sol, nvals = solution_lines(tpl, new, name_map)
                probes["CF"].append({**{k: ref[k] for k in ("family_id", "parent_id", "tier", "depth", "shape",
                                                           "name_mapping_sha256", "order_signature_sha256",
                                                           "name_mapping_index", "order_index", "name_map")},
                                     "id": ref["id"] + "-cf", "variant_id": 0, "prompt": prompt, "target": target,
                                     "answer": answer, "condition": "counterfactual", "probe": "CF",
                                     "probe_unit": f"{fid}/cf", "cf_slot": slot,
                                     "gold_lines": [[name_map[i], line, nvals[i]] for i, line in sol],
                                     "all_values": {name_map[i]: v for i, v in enumerate(nvals)},
                                     "trained_values": {name_map[i]: v for i, v in enumerate(vals)},
                                     "trained_answer": vals[tpl["query"]]})
        # the one registered schedule of this world (v1 rule)
        files, schedules = {}, {}
        slots, quotas = [], {}
        for fid, fp in fams.items():
            level = (fp["f"] % 4 + args.rotation) % 4
            exposures = v1.LEVELS[level]
            quotas[fid] = {"tier": fp["f"] % 4, "level": level, "exposures": exposures}
            fam = sorted((p for p in train_ids if p.startswith(fid)), key=lambda p: parent_rank[p])
            if exposures < v1.TRAIN_PARENTS:
                slots.extend((p, level, exposures) for p in fam[:exposures])
            else:
                slots.extend((p, level, exposures) for p in fam for _ in range(exposures // v1.TRAIN_PARENTS))
        random.Random(int(digest(["vt-e1-order", args.rotation, args.seed])[:16], 16)).shuffle(slots)
        seen, events = collections.Counter(), []
        for pos, (p, level, exposures) in enumerate(slots):
            v = (seen[p] + var_off[p]) % 4
            r = by_key[p, v]
            events.append({"position": pos, "id": r["id"], "parent_id": p, "variant_id": v,
                           "family_id": r["family_id"], "tier": r["tier"], "level": level,
                           "family_exposures": exposures, "parent_occurrence_index": seen[p],
                           "name_mapping_sha256": r["name_mapping_sha256"],
                           "order_signature_sha256": r["order_signature_sha256"]})
            seen[p] += 1
        assert len(events) % 64 == 0
        key = f"schedule_k{args.rotation}_s{args.seed}"
        v1.save_jsonl(out / "schedules" / f"{key}.jsonl", events)
        files[key] = {"path": f"schedules/{key}.jsonl", "sha256": v1.sha_file(out / "schedules" / f"{key}.jsonl"),
                      "rows": len(events)}
        schedules[key] = {"rotation": args.rotation, "seed": args.seed, "events": len(events),
                          "steps": len(events) // 64, "quotas": quotas}
        v1.save_jsonl(out / "train.jsonl", rows_train)
        v1.save_jsonl(out / "dev_monitor.jsonl", dev_monitor)
        for name, part in probes.items():
            assert len({r["id"] for r in part}) == len(part)
            v1.save_jsonl(out / f"probe_{name}.jsonl", part)
            files[f"probe_{name}"] = {"path": f"probe_{name}.jsonl", "sha256": v1.sha_file(out / f"probe_{name}.jsonl"),
                                      "rows": len(part)}
        plan = {"families": {fid: {"template": fp["template"], "base_maps": fp["base"], "select_maps": fp["select"],
                                   "report_maps": fp["report"], "swap_maps": fp["swaps"],
                                   "swap_maps_strict": fp["swap_strict"], "template_redraws": fp["redraws"],
                                   "zero_coefficient_constants": fp["zero_coefficient_constants"],
                                   "orders": fp["orders"],
                                   "family_names": fp["names"], "tier": fp["f"] % 4,
                                   "g2_slot_name_pairs": fp["g2_pairs"],
                                   "regime_maps": {"major": "base map 0" if pred == "anchor" else
                                                   "permutation of base map 0 per row (name_map)",
                                                   "minor": "fresh per row (name_map)" + (
                                                       ", no G2 slot-name pair" if cov == "unc" else "")}}
                            for fid, fp in fams.items()}}
        (out / "eval_plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
        files["eval_plan"] = {"path": "eval_plan.json", "sha256": v1.sha_file(out / "eval_plan.json")}
        mean = lambda xs: sum(xs) / len(xs)
        depths = sorted({fp["template"]["depth"] for fp in fams.values()})
        design = {"study": STUDY + ("" if not FAMILY_OFFSET else "-depth%d_%d" % (depths[0], depths[-1])),
                  "family_offset": FAMILY_OFFSET,
                  "families": sorted(fams), "query_depths": depths,
                  "world": args.world, "regime": regime, "predictability_arm": pred,
                  "coverage_arm": cov, "major_rows": "k % 4 != 3 in exposure-priority order", "rotation": args.rotation,
                  "order_seed": args.seed, "contract_label": "RR-vartrace-v1-E1 (frozen v1 trainer/contract/evaluator)",
                  "stability": {"family": stab,
                                "mean_role_predictability": mean([s["role_predictability"] for s in stab.values()]),
                                "mean_multi_role_names": mean([s["multi_role_names"] for s in stab.values()]),
                                "mean_names": mean([s["names"] for s in stab.values()])}}
        manifest = {"protocol": v1.PROTOCOL, "status": "pass", "levels": list(v1.LEVELS), "seeds": [args.seed],
                    "design": design,
                    "train": {"path": str((out / "train.jsonl").resolve()), "sha256": v1.sha_file(out / "train.jsonl"),
                              "rows": len(rows_train)},
                    "dev": {"path": str((out / "dev_monitor.jsonl").resolve()),
                            "sha256": v1.sha_file(out / "dev_monitor.jsonl")},
                    "parent_rank_purpose": "vt-parent-subset-<family>", "variant_offset_purpose": "vt-variant-offset",
                    "files": files, "schedules": schedules, "probe_rows": {k: len(v) for k, v in probes.items()},
                    "compiler_sha256": v1.sha_file(Path(__file__)), "v1_compiler_sha256": v1.sha_file(Path(v1.__file__)),
                    "task_sha256": v1.sha_file(Path(__file__).parent / "vt_task.py")}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        summary[regime] = {"train_rows": len(rows_train), "probe_rows": manifest["probe_rows"],
                           "steps": schedules[key]["steps"],
                           "role_predictability": round(design["stability"]["mean_role_predictability"], 3),
                           "multi_role_names": round(design["stability"]["mean_multi_role_names"], 3)}
    print(json.dumps({"status": "pass", "world": args.world, "rotation": args.rotation, "regimes": summary}))


if __name__ == "__main__":
    main()
