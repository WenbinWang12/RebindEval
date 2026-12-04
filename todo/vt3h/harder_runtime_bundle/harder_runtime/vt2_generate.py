"""Compile one VarTrace-v2 name-role-stability world (CPU only, deterministic, refuses to overwrite).

Same task, template rule, parents, premise orders, schedule rule, probe rules and row format as VarTrace v1
(vt_generate.py), so the frozen v1 trainer, schedule contract and evaluator run unchanged (the manifest keeps the
contract label RR-vartrace-v1-E1; the study is named in manifest["design"]). What changes:
  * world w: every random draw (name pool, templates, parents, name maps, orders, counterfactuals) comes from the v1
    generators keyed by an extra "world<w>"; world 0 reproduces the v1 draws exactly;
  * regime = how training rows are named (rows, parents, orders, schedule and exposures are otherwise identical):
      fixed  - every training row of a family uses the family's first base name map (a name always has one role);
      maps8  - the v1 assignment over the 8 base maps (parent p, variant v -> map (a_p + 2v) % 8);
      random - every training row gets its own map drawn from the family's base names (no map repeats and none equals
               a base, selection, report or swap map), so a name carries no role information;
  * probes shared by the three regimes of a world (byte-identical files): G1 = 16 dev parents under the first base map
    (a training surface under fixed/maps8, an unseen one under random); G2 = the v1 report maps (no slot gets a name it
    has in any base map); SW = permutations of the first base map's names in which no slot keeps a name it has in any
    base map (familiar names in new roles); S = the v1 selection panel. M and CF follow the v1 rule on the regime's own
    training rows.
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

STUDY = "RR-vartrace-v2-stability"
REGIMES = ("fixed", "maps8", "random")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--rotation", type=int, required=True)
    ap.add_argument("--seed", type=int, default=20261022)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rng_for = use_world(args.world)
    pool = vt_task.name_pool()
    fams, parents = {}, {}
    for f in range(v1.FAMILIES):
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

    args.out.mkdir(parents=True)
    summary = {}
    for regime in REGIMES:
        out = args.out / regime
        (out / "schedules").mkdir(parents=True)
        rows_train, dev_monitor, stab = [], [], {}
        for fid, fp in fams.items():
            ids = fp["ids"]
            rrng = rng_for("random-maps", fp["f"])
            used = set(probe_maps[fid])

            def fresh():
                while True:
                    m = rrng.sample(fp["names"], fp["n"])
                    if tuple(m) not in used:
                        used.add(tuple(m))
                        return m

            offs = v1.hash_rank(ids[:v1.TRAIN_PARENTS], f"vt-surface-offset-{fid}")
            offs2 = v1.hash_rank(ids[:v1.TRAIN_PARENTS], f"vt-order-offset-{fid}")
            fam_rows = []
            for pid in ids[:v1.TRAIN_PARENTS]:
                for v in range(4):
                    oi = (offs2[pid] + 3 * v) % v1.TRAIN_ORDERS
                    if regime == "maps8":
                        mi = (offs[pid] + 2 * v) % v1.TRAIN_MAPS
                        m = fp["base"][mi]
                    elif regime == "fixed":
                        mi, m = 0, fp["base"][0]
                    else:
                        mi, m = -1, fresh()
                    r = make(fid, pid, m, fp["orders"][oi], variant_id=v, name_mapping_index=mi, order_index=oi,
                             condition="train")
                    r["id"] = f"{pid}-v{v}"
                    fam_rows.append(r)
            rows_train.extend(fam_rows)
            stab[fid] = stability(fam_rows)
            for i, pid in enumerate(ids[v1.TRAIN_PARENTS + 32:v1.TRAIN_PARENTS + 36]):
                oi = (i * 5) % v1.TRAIN_ORDERS
                if regime == "maps8":
                    mi = (i * 2) % v1.TRAIN_MAPS
                    m = fp["base"][mi]
                elif regime == "fixed":
                    mi, m = 0, fp["base"][0]
                else:
                    mi, m = -1, fresh()
                r = make(fid, pid, m, fp["orders"][oi], variant_id=0, name_mapping_index=mi, order_index=oi,
                         condition="seen")
                r["id"] = f"{pid}-mon"
                dev_monitor.append(r)
        by_key = {(r["parent_id"], r["variant_id"]): r for r in rows_train}
        train_ids = sorted({r["parent_id"] for r in rows_train})
        parent_rank = {}
        for fid in fams:
            parent_rank.update(v1.hash_rank([p for p in train_ids if p.startswith(fid)], f"vt-parent-subset-{fid}"))
        var_off = {p: r % 4 for p, r in v1.hash_rank(train_ids, "vt-variant-offset").items()}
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
                                   "regime_maps": ([fp["base"][0]] if regime == "fixed" else fp["base"]
                                                   if regime == "maps8" else "per-row (name_map)")}
                            for fid, fp in fams.items()}}
        (out / "eval_plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
        files["eval_plan"] = {"path": "eval_plan.json", "sha256": v1.sha_file(out / "eval_plan.json")}
        mean = lambda xs: sum(xs) / len(xs)
        design = {"study": STUDY, "world": args.world, "regime": regime, "rotation": args.rotation,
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
