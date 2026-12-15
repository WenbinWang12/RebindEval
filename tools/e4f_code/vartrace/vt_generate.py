"""Compile the VarTrace E1 registration (CPU only, deterministic, refuses to overwrite).

Mirrors the RR-surface-v4 E1 design on a second task:
  * 16 families (query depth 2..5 x 4 shapes), tier = family % 4 so every frequency level holds one family per depth;
    256 training parents and 64 dev parents per family;
  * training surfaces: 8 name maps x 8 premise orders per family; parent p's variant v uses name map (a_p + 2v) % 8 and
    order (b_p + 3v) % 8 (four distinct maps and orders per parent; hash-balanced a_p, b_p);
  * schedules: family f in rotation k gets LEVELS[(tier(f)+k) % 4] exposures (10240/512/128/32); levels below 256 use
    the first E parents of a fixed per-family hash order (nested subsets), the top level repeats all 256 parents 40
    times; seeded shuffle per (rotation, seed); each parent's variants rotate in order of appearance from a hashed offset;
  * probes: M = first 16 parents of every nested subset with their first trained variant (identical to the training
    row); G1 = 16 dev parents per family on a seen surface; G2 = the same G1 parents and premise order under six
    report-only held-out name maps (8 parents per map, alternating halves); CF = every M row with one constant on the
    query path changed so the answer changes (same surface; the trained answer and values are stored); S (LR selection)
    = 16 other dev parents per family under two selection maps (namex: seen order; bothx: held-out order);
  * held-out maps draw names from the family's training names but give no slot a name it had in any training map;
    selection and report maps are disjoint.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vt_task import digest, make_template, instantiate, evaluate, render, solution_lines, closure, name_pool, rng_for, MOD

PROTOCOL = "RR-vartrace-v1-E1"
LEVELS = (10240, 512, 128, 32)
SEEDS = (20261022, 20261021, 20261023)
FAMILIES, TRAIN_PARENTS, DEV_PARENTS = 16, 256, 64
TRAIN_MAPS, TRAIN_ORDERS, SELECT_MAPS, REPORT_MAPS, SELECT_ORDERS = 8, 8, 2, 6, 2


def sha_file(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def hash_rank(items, purpose):
    return {x: i for i, x in enumerate(sorted(items, key=lambda x: digest([purpose, x])))}


def heldout_map(train_maps, names, n_slots, rng, avoid):
    for _ in range(100000):
        cand = rng.sample(names, n_slots)
        if any(cand[s] == m[s] for m in train_maps for s in range(n_slots)):
            continue
        if tuple(cand) in avoid:
            continue
        return cand
    raise RuntimeError("no held-out name map found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    pool = name_pool()
    plan, rows_train, parents = {"families": {}}, [], {}
    probes = {k: [] for k in ("M", "G1", "G2", "CF", "S")}
    dev_monitor = []
    for f in range(FAMILIES):
        fid = f"vt{f:02d}"
        tpl = make_template(f)
        n = len(tpl["slots"])
        rng = rng_for("surfaces", f)
        train_maps = [rng.sample(pool, n) for _ in range(TRAIN_MAPS)]
        fam_names = sorted({x for m in train_maps for x in m})
        taken = {tuple(m) for m in train_maps}
        select_maps, report_maps = [], []
        for bucket, count in ((select_maps, SELECT_MAPS), (report_maps, REPORT_MAPS)):
            for _ in range(count):
                m = heldout_map(train_maps, fam_names, n, rng, taken)
                taken.add(tuple(m))
                bucket.append(m)
        orders = []
        while len(orders) < TRAIN_ORDERS + SELECT_ORDERS:
            o = list(range(n))
            rng.shuffle(o)
            if o not in orders:
                orders.append(o)
        plan["families"][fid] = {"template": tpl, "train_maps": train_maps, "select_maps": select_maps,
                                 "report_maps": report_maps, "orders": orders, "tier": f % 4}
        # parents: constants with distinct query answers not required; unique (consts) per family
        prng = rng_for("parents", f)
        seen_consts, fam_parents = set(), []
        while len(fam_parents) < TRAIN_PARENTS + DEV_PARENTS:
            c = instantiate(tpl, prng)
            key = tuple(sorted(c.items()))
            if key in seen_consts:
                continue
            seen_consts.add(key)
            fam_parents.append(c)
        ids = [f"{fid}-p{i:03d}" for i in range(TRAIN_PARENTS + DEV_PARENTS)]
        for pid, c in zip(ids, fam_parents):
            parents[pid] = {"family_id": fid, "consts": {str(k): v for k, v in c.items()},
                            "split": "train" if int(pid[-3:]) < TRAIN_PARENTS else "dev"}

        def make(pid, name_map, order, **meta):
            c = {int(k): v for k, v in parents[pid]["consts"].items()}
            prompt, target, answer = render(tpl, c, name_map, order)
            sol, vals = solution_lines(tpl, c, name_map)
            return {"prompt": prompt, "target": target, "answer": answer, "family_id": fid, "parent_id": pid,
                    "tier": f % 4, "depth": tpl["depth"], "shape": tpl["shape"],
                    "name_mapping_sha256": digest(name_map), "order_signature_sha256": digest(order),
                    "gold_lines": [[name_map[i], line, vals[i]] for i, line in sol],
                    "all_values": {name_map[i]: v for i, v in enumerate(vals)}, **meta}

        offs = hash_rank(ids[:TRAIN_PARENTS], f"vt-surface-offset-{fid}")
        offs2 = hash_rank(ids[:TRAIN_PARENTS], f"vt-order-offset-{fid}")
        for pid in ids[:TRAIN_PARENTS]:
            for v in range(4):
                mi, oi = (offs[pid] + 2 * v) % TRAIN_MAPS, (offs2[pid] + 3 * v) % TRAIN_ORDERS
                r = make(pid, train_maps[mi], orders[oi], variant_id=v, name_mapping_index=mi, order_index=oi,
                         condition="train")
                r["id"] = f"{pid}-v{v}"
                rows_train.append(r)
        # dev parents: 16 G1/G2, 16 S, 4 dev monitor (seen surfaces), rest unused
        dev = ids[TRAIN_PARENTS:]
        g1, s_par, mon = dev[:16], dev[16:32], dev[32:36]
        for i, pid in enumerate(g1):
            mi, oi = i % TRAIN_MAPS, (i * 3) % TRAIN_ORDERS
            r = make(pid, train_maps[mi], orders[oi], variant_id=0, name_mapping_index=mi, order_index=oi,
                     condition="seen", probe="G1", probe_unit=f"{fid}/g1")
            r["id"] = f"{pid}-g1"
            probes["G1"].append(r)
            for k, m in enumerate(report_maps):
                if (i // 8) != (k % 2):
                    continue
                r = make(pid, m, orders[oi], variant_id=0, name_mapping_index=TRAIN_MAPS + SELECT_MAPS + k,
                         order_index=oi, condition="name", probe="G2", probe_unit=f"{fid}/n{k}")
                r["id"] = f"{pid}-n{k}-o{oi}"
                probes["G2"].append(r)
        for i, pid in enumerate(s_par):
            k = i % SELECT_MAPS
            for cond, oi in (("namex", (i * 3) % TRAIN_ORDERS), ("bothx", TRAIN_ORDERS + (i % SELECT_ORDERS))):
                r = make(pid, select_maps[k], orders[oi], variant_id=0, name_mapping_index=TRAIN_MAPS + k,
                         order_index=oi, condition=cond, selection_condition=cond, probe="S",
                         probe_unit=f"{fid}/s{k}")
                r["id"] = f"{pid}-s{k}-{cond}"
                probes["S"].append(r)
        for i, pid in enumerate(mon):
            mi, oi = (i * 2) % TRAIN_MAPS, (i * 5) % TRAIN_ORDERS
            r = make(pid, train_maps[mi], orders[oi], variant_id=0, name_mapping_index=mi, order_index=oi,
                     condition="seen")
            r["id"] = f"{pid}-mon"
            dev_monitor.append(r)
    by_key = {(r["parent_id"], r["variant_id"]): r for r in rows_train}
    train_ids = sorted({r["parent_id"] for r in rows_train})
    parent_rank = {}
    for fid in plan["families"]:
        parent_rank.update(hash_rank([p for p in train_ids if p.startswith(fid)], f"vt-parent-subset-{fid}"))
    var_off = {p: r % 4 for p, r in hash_rank(train_ids, "vt-variant-offset").items()}
    # M and CF probes
    for fid, fp in plan["families"].items():
        tpl = fp["template"]
        fam = sorted((p for p in train_ids if p.startswith(fid)), key=lambda p: parent_rank[p])
        for pid in fam[:16]:
            ref = by_key[pid, var_off[pid]]
            m = {**ref, "probe": "M", "probe_unit": f"{fid}/m", "id": ref["id"] + "-m", "condition": "train"}
            probes["M"].append(m)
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
            mi, oi = ref["name_mapping_index"], ref["order_index"]
            name_map, order = fp["train_maps"][mi], fp["orders"][oi]
            prompt, target, answer = render(tpl, new, name_map, order)
            sol, nvals = solution_lines(tpl, new, name_map)
            probes["CF"].append({**{k: ref[k] for k in ("family_id", "parent_id", "tier", "depth", "shape",
                                                       "name_mapping_sha256", "order_signature_sha256",
                                                       "name_mapping_index", "order_index")},
                                 "id": ref["id"] + "-cf", "variant_id": 0, "prompt": prompt, "target": target,
                                 "answer": answer, "condition": "counterfactual", "probe": "CF",
                                 "probe_unit": f"{fid}/cf", "cf_slot": slot,
                                 "gold_lines": [[name_map[i], line, nvals[i]] for i, line in sol],
                                 "all_values": {name_map[i]: v for i, v in enumerate(nvals)},
                                 "trained_values": {name_map[i]: v for i, v in enumerate(vals)},
                                 "trained_answer": vals[tpl["query"]]})
    # schedules
    args.out.mkdir(parents=True)
    (args.out / "schedules").mkdir()
    files, schedules = {}, {}
    for rotation in range(4):
        for seed in SEEDS:
            slots, quotas = [], {}
            for fid, fp in plan["families"].items():
                level = (fp["tier"] + rotation) % 4
                exposures = LEVELS[level]
                quotas[fid] = {"tier": fp["tier"], "level": level, "exposures": exposures}
                fam = sorted((p for p in train_ids if p.startswith(fid)), key=lambda p: parent_rank[p])
                if exposures < TRAIN_PARENTS:
                    slots.extend((p, level, exposures) for p in fam[:exposures])
                else:
                    slots.extend((p, level, exposures) for p in fam for _ in range(exposures // TRAIN_PARENTS))
            random.Random(int(digest(["vt-e1-order", rotation, seed])[:16], 16)).shuffle(slots)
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
            key = f"schedule_k{rotation}_s{seed}"
            save_jsonl(args.out / "schedules" / f"{key}.jsonl", events)
            files[key] = {"path": f"schedules/{key}.jsonl", "sha256": sha_file(args.out / "schedules" / f"{key}.jsonl"),
                          "rows": len(events)}
            schedules[key] = {"rotation": rotation, "seed": seed, "events": len(events), "steps": len(events) // 64,
                              "quotas": quotas}
    save_jsonl(args.out / "train.jsonl", rows_train)
    save_jsonl(args.out / "dev_monitor.jsonl", dev_monitor)
    for name, part in probes.items():
        assert len({r["id"] for r in part}) == len(part)
        save_jsonl(args.out / f"probe_{name}.jsonl", part)
        files[f"probe_{name}"] = {"path": f"probe_{name}.jsonl", "sha256": sha_file(args.out / f"probe_{name}.jsonl"),
                                  "rows": len(part)}
    (args.out / "eval_plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    files["eval_plan"] = {"path": "eval_plan.json", "sha256": sha_file(args.out / "eval_plan.json")}
    manifest = {"protocol": PROTOCOL, "status": "pass", "levels": list(LEVELS), "seeds": list(SEEDS),
                "train": {"path": str((args.out / "train.jsonl").resolve()), "sha256": sha_file(args.out / "train.jsonl"),
                          "rows": len(rows_train)},
                "dev": {"path": str((args.out / "dev_monitor.jsonl").resolve()),
                        "sha256": sha_file(args.out / "dev_monitor.jsonl")},
                "parent_rank_purpose": "vt-parent-subset-<family>", "variant_offset_purpose": "vt-variant-offset",
                "files": files, "schedules": schedules, "probe_rows": {k: len(v) for k, v in probes.items()},
                "compiler_sha256": sha_file(Path(__file__)), "task_sha256": sha_file(Path(__file__).parent / "vt_task.py")}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"status": "pass", "train_rows": len(rows_train), "probe_rows": manifest["probe_rows"],
                      "steps": {k: v["steps"] for k, v in schedules.items()}}))


if __name__ == "__main__":
    main()
