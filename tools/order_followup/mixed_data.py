"""Construct and audit the within-family fixed versus rotating intervention."""
from collections import Counter, defaultdict
from itertools import combinations

from . import probes

digest = probes.vt_task.digest
MATCHED_ARMS = ("seen_fixed", "swap_fixed", "seen_rotating", "swap_rotating")


def design(families, mirror):
    """Two complementary assignments. The same CVC words change treatment."""
    if mirror not in (0, 1):
        raise ValueError("Expected a binary mirror index")
    ds = probes.split_design(families)
    if mirror:
        for d in ds.values():
            change = dict(zip(d["fixed"] + d["rotating"], d["rotating"] + d["fixed"]))
            d["fixed"], d["rotating"] = d["rotating"], d["fixed"]
            d["maps"] = [[change[x] for x in row] for row in d["maps"]]
            d["held"] = {change[x]: slots for x, slots in d["held"].items()}
    return ds


def train_rows(v1, ds, mirror):
    """Balance the four distinct split maps exactly, even for 32 events.

    The eight split map indices repeat after four. The original map index
    frequencies vary in the less frequent families, so retaining them would
    confound slot diversity with name frequency. Reassign only that index.
    """
    events = v1["schedule"]
    ids = [e["id"] for e in events]
    if len(ids) != 682 * 64:
        raise ValueError("Expected one full pass")
    for i, e in enumerate(events):
        row = v1["train"][e["id"]]
        if e["position"] != i or any(e[k] != row[k] for k in
                ("family_id", "parent_id", "variant_id", "name_mapping_sha256")):
            raise ValueError(f"Bad source event {i}")
    buckets = defaultdict(list)
    for rid, freq in Counter(ids).items():
        buckets[v1["train"][rid]["family_id"], freq].append(rid)
    rows, counts = {}, defaultdict(Counter)
    for (fid, freq), members in sorted(buckets.items()):
        fam, d = v1["families"][fid], ds[fid]
        if len(members) % 4 or len(set(map(tuple, d["maps"]))) != 4:
            raise ValueError("Cannot balance split maps")
        for j, rid in enumerate(sorted(members, key=lambda k: digest(["mixed-v1", k]))):
            row = v1["train"][rid]
            index = (j % 4) ^ mirror
            counts[fid][index] += freq
            names = d["maps"][index]
            consts = probes.consts_of(fam, row, probes.source_names(fam, row))
            new = probes.render(fam, consts, names, row["order_index"])
            if (new["answer"] != row["answer"] or
                    [x[2] for x in new["gold_lines"]] != [x[2] for x in row["gold_lines"]]):
                raise ValueError(f"Changed values for {rid}")
            rows[rid] = {**row, **new, "name_mapping_index": index,
                         "name_mapping_sha256": digest(names)}
    audit = {}
    for fid, d in ds.items():
        maps = counts[fid]
        if set(maps) != set(range(4)) or len(set(maps.values())) != 1:
            raise ValueError(f"Unbalanced map counts in {fid}")
        slots = defaultdict(Counter)
        for m, n in maps.items():
            for s, x in enumerate(d["maps"][m]):
                slots[x][s] += n
        for x in d["fixed"] + d["rotating"]:
            if (sorted(slots[x]) != d["held"][x] or sum(slots[x].values()) * 2 != sum(maps.values())
                    or len(set(slots[x].values())) != 1):
                raise ValueError(f"Exposure mismatch for {x}")
        audit[fid] = dict(events=sum(maps.values()), per_name=2 * maps[0], per_map=maps[0])
    return rows, ids, audit


def panel(v1, ds):
    """Same two on-path slots per parent, both kinds of swap, mirrored across models."""
    extra = probes.split_probes(v1, ds)
    out = [dict(r, panel="diagnostic") for r in extra["rows"]]
    for src in v1["G1"]:
        fid, pid = src["family_id"], src["parent_id"]
        d, fam = ds[fid], v1["families"][fid]
        consts = probes.consts_of(fam, src, probes.source_names(fam, src))
        path, _ = probes.roles(fam["template"])
        n = len(d["fixed"])
        # In maps 0 and 1 a fixed and a rotating name at slot s are
        # counterparts. Avoid rotating into any previously held slot.
        pairs = [(a, b) for a, b in combinations(path, 2)
                 if a % 2 == b % 2 and (b-a) % n not in (1, n-1)]
        if not pairs:
            raise ValueError(f"No matched pair for {fid}")
        # Prefer slots whose rotating names are always written in the training
        # solution. vt03 has no pair satisfying both this and the parity rule.
        a, b = min(pairs, key=lambda pair: (sum((s+1) % n not in path for s in pair),
                                           digest(["path-pair", pid, pair])))
        for kind, m in (("fixed", a % 2), ("rotating", 1 - a % 2)):
            base = d["maps"][m]
            if not {base[a], base[b]} <= set(d[kind]):
                raise ValueError("Wrong treatment")
            for op in ("seen", "swap"):
                names = list(base)
                if op == "swap":
                    names[a], names[b] = names[b], names[a]
                    if a in d["held"][names[a]] or b in d["held"][names[b]]:
                        raise ValueError("Test slot seen in training")
                arm = op + "_" + kind
                out.append(probes.render(fam, consts, names, src["order_index"],
                    family_id=fid, parent_id=pid, tier=src["tier"], panel="matched",
                    arm=arm, pair=[a, b], both_always_path=all((s+1) % n in path for s in (a, b)),
                    id=f"{pid}/matched/{arm}"))
    if len(set(r["id"] for r in out)) != len(out):
        raise ValueError("Duplicate probe id")
    if {r["parent_id"] for r in out} & {r["parent_id"] for r in v1["train"].values()}:
        raise ValueError("Evaluation parent in training")
    return out


def build(data, block, mirror):
    v1 = probes.load(data, block)
    ds = design(v1["families"], mirror)
    rows, ids, exposure = train_rows(v1, ds, mirror)
    evaluations = panel(v1, ds)
    audit = dict(block=block, mirror=mirror, schedule_sha256=probes.SCHEDULES[block][1],
                 exposure=exposure, design_sha256=digest(ds), events_sha256=digest(ids),
                 training_sha256=digest([[k, rows[k]["prompt"], rows[k]["target"]] for k in sorted(rows)]),
                 evaluation_sha256=digest(evaluations),
                 panels=dict(Counter(r["panel"] + "/" + r["arm"] for r in evaluations)))
    return rows, ids, evaluations, audit
