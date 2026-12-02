"""Independent audit of one compiled VarTrace-v3 regime directory (CPU only); writes DATA_AUDIT.json and
PROBE_NOVELTY.json next to the data.

Checks of the v2 audit (vt2_audit.py), each reported with its count: every training and probe gold passes the exact
checker; every row's stored name map reproduces its gold lines, value table and name-map digest; M rows are byte-equal
to training rows; G1/G2/SW/S parents are untrained dev parents (G1 = G2 = SW parents, S disjoint); G2 and S maps give
no slot a name it has in any base map and use only the family's base names; SW maps are derangements of base map 0
(the first swap_maps_strict of them also follow the G2 slot rule); base, selection, report and swap maps are pairwise
distinct; no training row uses a G2, SW or S map; G2 and SW differ from G1 only in names; every CF answer differs from
the trained answer and the CF prompt differs from its M prompt in exactly one premise; the registered schedule passes
the frozen contract; the stability statistic recomputed here equals the manifest's; sibling regime directories hold
identical shared probe files (and, with --compare-shared, so does the given v2 directory of the same world).
v3 rules, with the exposure-priority order re-derived from the contract's hash rank: rows k % 4 != 3 are major (anchor:
base map 0; perm: a permutation of base map 0's names other than map 0 with no G2 slot-name pair), the others minor
(distinct maps from the family's base names, never a base or probe map; unc: no G2 slot-name pair); G1's map is a
training map exactly under anchor. Exposure audit over the registered schedule, per family: token exposures of every
name, exposures and distinct count of G2 slot-name pairs, exposures of SW slot-name pairs, event-weighted role
predictability; the sibling with the other predictability arm and the same coverage arm must have identical minor maps,
name token exposures and G2 pair exposures.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vt_task import check, closure, digest  # noqa: E402
import surface_contract as vt_contract  # noqa: E402

SHARED = ("G1", "G2", "SW", "S")


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def roles(train):
    """(parent, variant) -> True for major rows: k % 4 != 3 in exposure-priority order (contract hash rank)."""
    ids = sorted({r["parent_id"] for r in train})
    var_off = {p: r % 4 for p, r in vt_contract._rank(ids, "vt-variant-offset").items()}
    out = {}
    for fid in sorted({r["family_id"] for r in train}):
        fam = [p for p in ids if p.startswith(fid)]
        rank = vt_contract._rank(fam, f"vt-parent-subset-{fid}")
        order = sorted(((p, v) for p in fam for v in range(4)), key=lambda pv: ((pv[1] - var_off[pv[0]]) % 4, rank[pv[0]]))
        out.update({key: k % 4 != 3 for k, key in enumerate(order)})
    return out


def exposures(d, plan):
    """Per family over the registered schedule: name token exposures, G2 / SW slot-name pair exposures, distinct G2
    pairs seen, event-weighted role predictability; and the minor rows' maps."""
    man = json.loads((d / "manifest.json").read_text())
    train = {r["id"]: r for r in rows(d / "train.jsonl")}
    major = roles(list(train.values()))
    key = next(k for k in man["files"] if k.startswith("schedule_"))
    tok = collections.defaultdict(collections.Counter)
    slots = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    g2e, swe, g2seen = collections.Counter(), collections.Counter(), collections.defaultdict(set)
    for e in rows(d / man["files"][key]["path"]):
        r = train[e["id"]]
        fid, m = r["family_id"], r["name_map"]
        g2 = {tuple(p) for p in plan[fid]["g2_slot_name_pairs"]}
        sw = {(s, x) for mm in plan[fid]["swap_maps"] for s, x in enumerate(mm)}
        for s, x in enumerate(m):
            tok[fid][x] += 1
            slots[fid][x][s] += 1
            g2e[fid] += (s, x) in g2
            swe[fid] += (s, x) in sw
            if (s, x) in g2:
                g2seen[fid].add((s, x))
    out = {}
    for fid in plan:
        total = sum(sum(c.values()) for c in slots[fid].values())
        out[fid] = {"name_tokens": dict(sorted(tok[fid].items())), "g2_pair_exposures": g2e[fid],
                    "g2_pairs_seen": len(g2seen[fid]), "g2_pairs": len(plan[fid]["g2_slot_name_pairs"]),
                    "sw_pair_exposures": swe[fid], "names_exposed": len(tok[fid]), "family_names": len(plan[fid]["family_names"]),
                    "event_role_predictability": sum(max(c.values()) for c in slots[fid].values()) / total}
    minor = {(r["parent_id"], r["variant_id"]): tuple(r["name_map"]) for r in train.values()
             if not major[r["parent_id"], r["variant_id"]]}
    return out, minor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--compare-shared", type=Path, help="v2 regime directory of the same world (shared probes)")
    args = ap.parse_args()
    d = args.data
    man = json.loads((d / "manifest.json").read_text())
    regime = man["design"]["regime"]
    pred, cov = man["design"]["predictability_arm"], man["design"]["coverage_arm"]
    plan = json.loads((d / "eval_plan.json").read_text())["families"]
    train = rows(d / "train.jsonl")
    dev = rows(d / "dev_monitor.jsonl")
    probes = {p: rows(d / f"probe_{p}.jsonl") for p in ("M", "CF", *SHARED)}
    every = {"train": train, "dev": dev, **probes}
    res = {"regime": regime}
    res["rows"] = {k: len(v) for k, v in every.items()}
    res["gold_ok"] = {k: sum(check(r, r["target"])["first_error"] == "ok" for r in v) for k, v in every.items()}
    consistent = 0
    for r in (x for v in every.values() for x in v):
        tpl = plan[r["family_id"]]["template"]
        m = r["name_map"]
        consistent += ([g[0] for g in r["gold_lines"]] == [m[i] for i in closure(tpl)]
                       and set(r["all_values"]) == set(m) and len(set(m)) == len(m) == len(tpl["slots"])
                       and r["name_mapping_sha256"] == digest(m)
                       and all(f"{x} = " in r["prompt"] for x in m))
    res["name_map_consistent"] = consistent
    train_parents = {r["parent_id"] for r in train}
    by_text = {(t["prompt"], t["target"]) for t in train}
    res["M_equal_training_row"] = sum((r["prompt"], r["target"]) in by_text for r in probes["M"])
    for p in SHARED:
        res[f"{p}_parents_untrained"] = sum(r["parent_id"] not in train_parents for r in probes[p])
    g1_par = {r["parent_id"] for r in probes["G1"]}
    res["G1_G2_SW_same_parents"] = g1_par == {r["parent_id"] for r in probes["G2"]} == {r["parent_id"] for r in probes["SW"]}
    res["S_disjoint_G1"] = not ({r["parent_id"] for r in probes["S"]} & g1_par)
    major = roles(train)
    bad = collections.Counter()
    train_maps = collections.defaultdict(list)
    for r in train:
        train_maps[r["family_id"]].append(tuple(r["name_map"]))
    for fid, fp in plan.items():
        base = [tuple(m) for m in fp["base_maps"]]
        names = set(fp["family_names"])
        bad["family_names_not_base_union"] += names != {x for m in base for x in m}
        slot_names = [{m[s] for m in base} for s in range(len(base[0]))]
        for kind in ("select_maps", "report_maps", "swap_maps"):
            for i, m in enumerate(fp[kind]):
                pairs = sum(m[s] in slot_names[s] for s in range(len(m)))
                if kind == "swap_maps" and i >= fp["swap_maps_strict"]:
                    res.setdefault("swap_nonstrict_seen_pairs", {})[f"{fid}/w{i}"] = pairs
                else:
                    bad[f"{kind}_slot_name_in_base"] += pairs
                bad[f"{kind}_foreign_names"] += sum(x not in names for x in m)
        for m in fp["swap_maps"]:
            bad["swap_not_permutation_of_base0"] += sorted(m) != sorted(base[0])
            bad["swap_keeps_base0_slot_name"] += sum(m[s] == base[0][s] for s in range(len(m)))
        allmaps = base + [tuple(m) for k in ("select_maps", "report_maps", "swap_maps") for m in fp[k]]
        bad["probe_or_base_maps_not_distinct"] += len(set(allmaps)) != len(allmaps)
        held = {tuple(m) for k in ("select_maps", "report_maps", "swap_maps") for m in fp[k]}
        tm = train_maps[fid]
        bad["training_row_uses_probe_map"] += sum(m in held for m in tm)
        g2 = {(s, m[s]) for m in fp["report_maps"] for s in range(len(base[0]))}
        bad["g2_pairs_registered"] += g2 != {tuple(p) for p in fp["g2_slot_name_pairs"]}
        minors = []
        for r in train:
            if r["family_id"] != fid:
                continue
            m = tuple(r["name_map"])
            has_g2 = any((s, x) in g2 for s, x in enumerate(m))
            if major[r["parent_id"], r["variant_id"]]:
                if pred == "anchor":
                    bad["regime_rule_major"] += m != base[0]
                else:
                    bad["regime_rule_major"] += sorted(m) != sorted(base[0]) or m == base[0] or has_g2 or m in held
            else:
                minors.append(m)
                bad["regime_rule_minor"] += m in set(base) or m in held or any(x not in names for x in m)
                bad["regime_rule_minor"] += cov == "unc" and has_g2
        bad["regime_rule_minor_repeats"] += len(set(minors)) != len(minors)
        res.setdefault("minor_rows", {})[fid] = len(minors)
        g1_in_train = base[0] in set(tm)
        bad["G1_map_training_status"] += g1_in_train != (pred == "anchor")
    res["map_checks"] = dict(bad)
    for r in probes["G1"]:
        bad["G1_not_base0"] += tuple(r["name_map"]) != tuple(plan[r["family_id"]]["base_maps"][0])
    for p, kind in (("G2", "report_maps"), ("SW", "swap_maps"), ("S", "select_maps")):
        for r in probes[p]:
            bad[f"{p}_map_not_registered"] += r["name_map"] not in plan[r["family_id"]][kind]
    g1 = {r["parent_id"]: r for r in probes["G1"]}
    for p in ("G2", "SW"):
        res[f"{p}_differs_from_G1_only_in_names"] = sum(
            r["order_index"] == g1[r["parent_id"]]["order_index"] and r["answer"] == g1[r["parent_id"]]["answer"]
            and r["name_map"] != g1[r["parent_id"]]["name_map"] for r in probes[p])
    m_by_parent = {r["parent_id"]: r for r in probes["M"]}
    one_line = 0
    for r in probes["CF"]:
        a, b = r["prompt"].splitlines(), m_by_parent[r["parent_id"]]["prompt"].splitlines()
        one_line += len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1
    res["CF_answer_differs"] = sum(r["answer"] != r["trained_answer"] for r in probes["CF"])
    res["CF_one_premise_changed"] = one_line
    sched = {}
    for key, item in man["files"].items():
        if key.startswith("schedule_"):
            steps = man["schedules"][key]["steps"]
            out = vt_contract.validate_manifest(d / "manifest.json", train=man["train"]["path"], dev=man["dev"]["path"],
                                                schedule=d / item["path"], distribution="balanced", steps=steps,
                                                schedule_total_steps=steps, global_batch_size=64)
            sched[key] = sorted(set(out["family_exposures"].values()))
    res["schedules_pass_contract"] = sched
    # independent stability statistic
    stab = {}
    for fid, tm in train_maps.items():
        slots = collections.defaultdict(collections.Counter)
        for m in tm:
            for s, x in enumerate(m):
                slots[x][s] += 1
        total = sum(sum(c.values()) for c in slots.values())
        stab[fid] = sum(max(c.values()) for c in slots.values()) / total
    mean_stab = sum(stab.values()) / len(stab)
    res["role_predictability"] = mean_stab
    res["stability_matches_manifest"] = abs(mean_stab - man["design"]["stability"]["mean_role_predictability"]) < 1e-12
    # novelty of each shared probe row relative to this regime's training rows
    seen_names = {fid: {x for m in tm for x in m} for fid, tm in train_maps.items()}
    seen_pairs = {fid: {(s, x) for m in tm for s, x in enumerate(m)} for fid, tm in train_maps.items()}
    novelty, by_probe = {}, {}
    for p in ("G1", "G2", "SW", "S"):
        acc = []
        for r in probes[p]:
            m, fid = r["name_map"], r["family_id"]
            item = {"unseen_names": sum(x not in seen_names[fid] for x in m) / len(m),
                    "seen_slot_name_pairs": sum((s, x) in seen_pairs[fid] for s, x in enumerate(m)) / len(m)}
            novelty[r["id"]] = item
            acc.append(item)
        by_probe[p] = {k: sum(a[k] for a in acc) / len(acc) for k in ("unseen_names", "seen_slot_name_pairs")}
    res["probe_novelty_mean"] = by_probe
    (d / "PROBE_NOVELTY.json").write_text(json.dumps({"regime": regime, "mean": by_probe, "rows": novelty}) + "\n")
    # sibling regimes share the probe files byte for byte
    siblings = [s for s in d.parent.iterdir() if s.is_dir() and s != d and (s / "manifest.json").exists()]
    res["shared_probe_files_identical_to_siblings"] = {
        s.name: all(sha(s / f"probe_{p}.jsonl") == sha(d / f"probe_{p}.jsonl") for p in SHARED) for s in siblings}
    if args.compare_shared:
        res["shared_probe_files_identical_to_v2"] = all(
            sha(args.compare_shared / f"probe_{p}.jsonl") == sha(d / f"probe_{p}.jsonl") for p in SHARED)
    # exposure audit and the matched sibling (other predictability arm, same coverage arm)
    expo, minor = exposures(d, plan)
    res["exposure"] = {"family": expo, "mean": {k: sum(e[k] for e in expo.values()) / len(expo) for k in
                                                ("g2_pair_exposures", "g2_pairs_seen", "sw_pair_exposures",
                                                 "names_exposed", "event_role_predictability")}}
    partner = d.parent / f"{'perm' if pred == 'anchor' else 'anchor'}_{cov}"
    if (partner / "manifest.json").exists():
        pexpo, pminor = exposures(partner, json.loads((partner / "eval_plan.json").read_text())["families"])
        res["matched_sibling"] = {"dir": partner.name, "minor_maps_identical": pminor == minor,
                                  "name_tokens_identical": all(pexpo[f]["name_tokens"] == expo[f]["name_tokens"] for f in expo),
                                  "g2_pair_exposures_identical": all(pexpo[f]["g2_pair_exposures"] == expo[f]["g2_pair_exposures"]
                                                                     for f in expo)}
    ok = (all(res["gold_ok"][k] == res["rows"][k] for k in res["rows"])
          and consistent == sum(res["rows"].values())
          and res["M_equal_training_row"] == res["rows"]["M"]
          and all(res[f"{p}_parents_untrained"] == res["rows"][p] for p in SHARED)
          and res["G1_G2_SW_same_parents"] and res["S_disjoint_G1"]
          and not any(bad.values())
          and all(res[f"{p}_differs_from_G1_only_in_names"] == res["rows"][p] for p in ("G2", "SW"))
          and res["CF_answer_differs"] == res["rows"]["CF"] and one_line == res["rows"]["CF"]
          and len(sched) >= 1 and res["stability_matches_manifest"]
          and all(res["shared_probe_files_identical_to_siblings"].values())
          and res.get("shared_probe_files_identical_to_v2", True)
          and all(v == 256 for v in res["minor_rows"].values())
          and all(v for k, v in res.get("matched_sibling", {}).items() if k != "dir"))
    res["all_bad_counts"] = dict(bad)
    audit = {"status": "pass" if ok else "fail", "manifest_sha256": sha(d / "manifest.json"), "checks": res,
             "auditor_sha256": sha(Path(__file__))}
    (d / "DATA_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"status": audit["status"], "regime": regime, "role_predictability": round(mean_stab, 3),
                      "exposure_mean": {k: round(v, 3) for k, v in res["exposure"]["mean"].items()},
                      "matched_sibling": res.get("matched_sibling"), "v2_shared": res.get("shared_probe_files_identical_to_v2"),
                      "novelty": by_probe, "bad": {k: v for k, v in bad.items() if v}}))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
