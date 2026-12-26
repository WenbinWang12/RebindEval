"""Build the fixed pairs using only VarTrace v1 and its tokenizer."""
import hashlib
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

VT = Path(__file__).resolve().parents[1] / "e4f_code" / "vartrace"
sys.path.insert(0, str(VT))
import vt_task

SCHEDULE = "schedules/schedule_k0_s20261021.jsonl"
FILES = {
    SCHEDULE: "7832b23b7d44528690868634b713dac46029d975cc6568fe00b42b5859c825b8",
    "train.jsonl": "62c52831a086666c6bc04c20c60ebacb541c821cff9777aa9aacb00b752fef03",
    "probe_M.jsonl": "e97d157237718c55d4a05cd8e4b8d305a80c8128c76efbd35c0b30133cfd34ff",
    "probe_G1.jsonl": "808f2ed1115d7528f2c3cd0a4c231d4dd21666d75954f48b4729d895ea82bec5",
    "probe_G2.jsonl": "e7913e5564734889ed7a67855e7477eb31583b131e83d7831dafd5290a89b5cf",
    "eval_plan.json": "26cce4160ab5ca05c2ae6d343dd11d3e82adf7ed785e907f058984c8434b63d3",
}
TOKENIZER = "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b"


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def validate(data):
    for name, expected in FILES.items():
        payload = (data / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"VarTrace file mismatch: {name}")


def exposure(data, families):
    maps = {(fid, vt_task.digest(m)): m for fid, meta in families.items() for m in meta["train_maps"]}
    counts = Counter()
    anchor_ids = {r["id"].removesuffix("-m") for r in rows(data / "probe_M.jsonl")}
    for event in rows(data / SCHEDULE):
        counts[event["family_id"], event["name_mapping_sha256"]] += 1
        anchor_ids.discard(event["id"])
    if anchor_ids or set(counts) != set(maps):
        raise ValueError("Unexposed M anchor or training map")
    names = defaultdict(lambda: defaultdict(Counter))
    for key, m in maps.items():
        for slot, name in enumerate(m):
            names[key[0]][name][slot] += counts[key]
    return names


def sites(row, family):
    names = family["report_maps"][row["name_mapping_index"] - 10]
    if vt_task.digest(names) != row["name_mapping_sha256"]:
        raise ValueError(row["id"])
    prefix = row["prompt"]
    defined = []
    for name, line, _ in row["gold_lines"]:
        slot = names.index(name)
        op = family["template"]["slots"][slot]
        if op["op"] in ("add", "sub", "addc"):
            x = op["args"][0]
            start = prefix + " " + " = ".join(line.split(" = ")[:2]) + " = "
            if x not in defined or not (row["prompt"] + row["target"]).startswith(
                    start + str(row["all_values"][names[x]]) + " "):
                raise ValueError("Gold prefix does not stop at the first operand")
            yield names, slot, x, start, tuple(defined), op["args"][1:]
        prefix += " " + line
        defined.append(slot)


def replace(text, old, new):
    return re.sub(r"\b" + re.escape(old) + r"\b", new, text)


def build(data, encode):
    """encode returns a list of token IDs without BOS or other special tokens."""
    validate(data)
    families = json.loads((data / "eval_plan.json").read_bytes())["families"]
    trained = exposure(data, families)
    pairs, flow = [], Counter()

    @lru_cache(None)
    def token_lengths(name):
        return tuple(len(encode(before + name + " =")) for before in (" ", "\n"))

    for r in rows(data / "probe_G2.jsonl"):
        fid = r["family_id"]
        fam, role = families[fid], trained[fid]
        banned = {tuple(m) for m in fam["select_maps"] + fam["report_maps"]}
        for names, slot, x, prefix, earlier, others in sites(r, fam):
            flow["arithmetic_sites"] += 1
            if any(i in role[n] for i, n in enumerate(names)):
                raise ValueError("G2 contains an exposed pair")
            values = [r["all_values"][n] for n in names]
            choices = []
            for name, by_role in sorted(role.items()):
                if name in names or len(by_role) != 1:
                    continue
                a, count = next(iter(by_role.items()))
                if a not in earlier or a == x or values.count(values[a]) != 1:
                    continue
                if tuple(names[:x] + [name] + names[x+1:]) in banned:
                    continue
                choices.append((a, name, count))
            if len({c[0] for c in choices}) < 2:
                flow["insufficient_roles"] += 1
                continue
            site_id = f"{r['id']}/s{slot}"
            # Prefer unrelated competitors, then matched within-family exposure.
            # The hash only breaks ties, independently of the model outputs.
            options = []
            for left, right in itertools.combinations(choices, 2):
                a, u, na = left
                b, v, nb = right
                if a == b or token_lengths(u) != token_lengths(v):
                    continue
                key = (a in others or b in others, abs(na-nb)/max(na, nb),
                       vt_task.digest([site_id, u, v]))
                options.append((key, left, right))
            for key, (a, u, na), (b, v, nb) in sorted(options):
                ab = [replace(prefix, names[x], n) for n in (u, v)]
                ids = [encode(p) for p in ab]
                if len(ids[0]) != len(ids[1]):
                    continue
                if ids[0] == ids[1] or len(ids[0]) > 512:
                    raise ValueError("Indistinguishable or truncated inputs")
                targets = [values[a], values[b], values[x]]
                token_ids = [encode(str(y))[0] for y in targets]
                if len(set(targets)) != 3 or len(set(token_ids)) != 3:
                    raise ValueError("Ambiguous values")
                for p, inp in zip(ab, ids):
                    for y, tok in zip(targets, token_ids):
                        if encode(p + str(y)) != inp + [tok]:
                            raise ValueError("Candidate is not a single contextual token")
                pairs.append(dict(id=site_id, family_id=fid, parent_id=r["parent_id"],
                                  operand=x, roles=[a, b], names=[u, v], exposures=[na, nb],
                                  second_operand_candidate=key[0], values=targets,
                                  token_ids=token_ids, prefixes=ab))
                break
            else:
                flow["no_token_match"] += 1
    flow["included"] = len(pairs)
    flow["families"] = len({p["family_id"] for p in pairs})
    flow["parents"] = len({p["parent_id"] for p in pairs})
    flow["by_family"] = dict(sorted(Counter(p["family_id"] for p in pairs).items()))
    flow["equal_exposure"] = sum(p["exposures"][0] == p["exposures"][1] for p in pairs)
    flow["without_second_operand"] = sum(not p["second_operand_candidate"] for p in pairs)
    if not pairs or len({p["id"] for p in pairs}) != len(pairs):
        raise ValueError("Empty or duplicate intervention panel")
    return {"flow": dict(flow), "pairs": pairs, "sha256": vt_task.digest(pairs)}
