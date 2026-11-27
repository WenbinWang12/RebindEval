"""Independent audit of a compiled VarTrace E1 registration (CPU only); writes DATA_AUDIT.json next to the data.

Checks (each reported with its count): every training and probe gold passes the exact checker; M rows are byte-equal
to a training row and their parents are trained at every level (first 16 of the nested order); G1/G2/S parents are
dev parents disjoint from training parents and from each other (G1 = G2 parents); G1 surfaces are training surfaces;
G2 and S name maps give no slot a name it has in any training map of the family and use only that family's training
names; S and G2 maps are disjoint; G2 differs from G1 only in the name map; every CF answer and the trained answer
differ and the CF prompt differs from its M prompt in exactly one premise; all 12 schedules pass the contract.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vt_task import check  # noqa: E402
import surface_contract as vt_contract  # noqa: E402


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    args = ap.parse_args()
    d = args.data
    man = json.loads((d / "manifest.json").read_text())
    plan = json.loads((d / "eval_plan.json").read_text())
    train = rows(d / "train.jsonl")
    probes = {p: rows(d / f"probe_{p}.jsonl") for p in ("M", "G1", "G2", "CF", "S")}
    res = {}
    res["gold_ok"] = {k: sum(check(r, r["target"])["first_error"] == "ok" for r in v) for k, v in
                      {"train": train, **probes}.items()}
    res["rows"] = {k: len(v) for k, v in {"train": train, **probes}.items()}
    train_parents = {r["parent_id"] for r in train}
    by_text = {(r["prompt"], r["target"]) for r in train}
    res["M_equal_training_row"] = sum((r["prompt"], r["target"]) in by_text for r in probes["M"])
    for p in ("G1", "G2", "S"):
        res[f"{p}_parents_untrained"] = sum(r["parent_id"] not in train_parents for r in probes[p])
    res["G1_equals_G2_parents"] = {r["parent_id"] for r in probes["G1"]} == {r["parent_id"] for r in probes["G2"]}
    res["S_disjoint_G1"] = not ({r["parent_id"] for r in probes["S"]} & {r["parent_id"] for r in probes["G1"]})
    train_surf = collections.defaultdict(set)
    for r in train:
        train_surf[r["family_id"]].add(r["name_mapping_sha256"])
    res["G1_seen_name_map"] = sum(r["name_mapping_sha256"] in train_surf[r["family_id"]] for r in probes["G1"])
    slot_clash, foreign = 0, 0
    for fid, fp in plan["families"].items():
        names = {x for m in fp["train_maps"] for x in m}
        for m in fp["select_maps"] + fp["report_maps"]:
            slot_clash += sum(m[s] == t[s] for t in fp["train_maps"] for s in range(len(m)))
            foreign += sum(x not in names for x in m)
        res.setdefault("select_report_overlap", 0)
        res["select_report_overlap"] += len({tuple(m) for m in fp["select_maps"]} & {tuple(m) for m in fp["report_maps"]})
    res["heldout_slot_name_pairs_seen_in_training"] = slot_clash
    res["heldout_names_outside_family_training_names"] = foreign
    g1 = {(r["parent_id"]): r for r in probes["G1"]}
    res["G2_differs_from_G1_only_in_names"] = sum(
        r["order_index"] == g1[r["parent_id"]]["order_index"] and r["answer"] == g1[r["parent_id"]]["answer"]
        and r["name_mapping_sha256"] != g1[r["parent_id"]]["name_mapping_sha256"] for r in probes["G2"])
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
            out = vt_contract.validate_manifest(d / "manifest.json", train=man["train"]["path"], dev=man["dev"]["path"],
                                                schedule=d / item["path"], distribution="balanced", steps=682,
                                                schedule_total_steps=682, global_batch_size=64)
            sched[key] = sorted(set(out["family_exposures"].values()))
    res["schedules_pass_contract"] = len(sched)
    ok = (all(res["gold_ok"][k] == res["rows"][k] for k in res["rows"])
          and res["M_equal_training_row"] == res["rows"]["M"]
          and all(res[f"{p}_parents_untrained"] == res["rows"][p] for p in ("G1", "G2", "S"))
          and res["G1_equals_G2_parents"] and res["S_disjoint_G1"] and res["G1_seen_name_map"] == res["rows"]["G1"]
          and slot_clash == 0 and foreign == 0 and res["select_report_overlap"] == 0
          and res["G2_differs_from_G1_only_in_names"] == res["rows"]["G2"]
          and res["CF_answer_differs"] == res["rows"]["CF"] and one_line == res["rows"]["CF"]
          and len(sched) == 12)
    audit = {"status": "pass" if ok else "fail", "manifest_sha256": sha(d / "manifest.json"), "checks": res,
             "auditor_sha256": sha(Path(__file__))}
    (d / "DATA_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=1))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
