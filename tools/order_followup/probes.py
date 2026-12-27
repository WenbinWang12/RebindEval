"""Evaluation panels and training data for the order follow-up. Pure Python; reads VarTrace v1 only.

Three constructions, all fixed before any checkpoint is scored:

* ``choice_sites``: positions where the next variable to write is chosen. The prefix is the prompt plus the
  reference solution up to a line boundary, rendered under four name maps that keep the problem and the
  numbers fixed.
* ``ladder``: Rebind problems in which exactly k names stand in a slot they never held in training.
* ``split_training`` and ``split_probes``: a training set in which half of the names of every family keep
  one slot and half rotate over two slots, with probes that displace one kind at a time.

A slot is on the path when it is in the dependency closure of the query, so the solution writes it. The
other slots are distractors.
"""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

VT = Path(__file__).resolve().parents[1] / "e4f_code" / "vartrace"
sys.path.insert(0, str(VT))
import vt_task

FILES = {
    "train.jsonl": "62c52831a086666c6bc04c20c60ebacb541c821cff9777aa9aacb00b752fef03",
    "probe_M.jsonl": "e97d157237718c55d4a05cd8e4b8d305a80c8128c76efbd35c0b30133cfd34ff",
    "probe_G1.jsonl": "808f2ed1115d7528f2c3cd0a4c231d4dd21666d75954f48b4729d895ea82bec5",
    "probe_G2.jsonl": "e7913e5564734889ed7a67855e7477eb31583b131e83d7831dafd5290a89b5cf",
    "eval_plan.json": "26cce4160ab5ca05c2ae6d343dd11d3e82adf7ed785e907f058984c8434b63d3",
}
SCHEDULES = {
    "k0-o22": ("schedules/schedule_k0_s20261022.jsonl",
               "c55863573778453d1c0fa69323fb1cbf66442e38672d11255c0cb56704128285"),
    "k2-o22": ("schedules/schedule_k2_s20261022.jsonl",
               "5f7d7c1894022d398c2704d9d34c0bb7ae8f50ca760af701d6072ac9407c7217"),
}
TRAIN_MAPS = 8
VARIANTS = ("seen", "rebind", "foreign", "novel")
SPLIT_ARMS = ("seen", "swap_fixed", "fresh_fixed", "swap_rotating", "fresh_rotating", "all_moved")


def sha(path):
    """SHA-256 of a file with LF line endings."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load(data, block=None):
    """Checked VarTrace v1 inputs. With ``block``, also the checked training rows and schedule."""
    data = Path(data)
    for name, digest in FILES.items():
        if name == "train.jsonl" and block is None:
            continue
        if sha(data / name) != digest:
            raise ValueError(f"VarTrace file mismatch: {name}")
    out = dict(families=json.loads((data / "eval_plan.json").read_bytes())["families"],
               M=rows(data / "probe_M.jsonl"), G1=rows(data / "probe_G1.jsonl"), G2=rows(data / "probe_G2.jsonl"))
    if block is not None:
        name, digest = SCHEDULES[block]
        if sha(data / name) != digest:
            raise ValueError(f"Schedule mismatch: {block}")
        out["schedule"] = rows(data / name)
        out["train"] = {r["id"]: r for r in rows(data / "train.jsonl")}
    return out


def roles(template):
    path = vt_task.closure(template)
    return path, [s for s in range(len(template["slots"])) if s not in path]


def trained_slots(family):
    """name -> set of slots it held in a training map of the family."""
    out = defaultdict(set)
    for m in family["train_maps"]:
        for slot, name in enumerate(m):
            out[name].add(slot)
    return out


def source_names(family, row):
    """Name map of a v1 probe or training row."""
    maps = family["train_maps"] + family["select_maps"] + family["report_maps"]
    names = maps[row["name_mapping_index"]]
    if vt_task.digest(names) != row["name_mapping_sha256"]:
        raise ValueError(row["id"])
    return names


def consts_of(family, row, names):
    """Constants of the parent of a rendered row, read back from its prompt."""
    prem = {}
    for line in row["prompt"].split("\n")[1:]:
        if line.startswith("Question:"):
            break
        name, rhs = line.split(" = ", 1)
        prem[name] = rhs.rstrip(".")
    consts = {}
    for i, slot in enumerate(family["template"]["slots"]):
        if slot["op"] == "const":
            consts[i] = int(prem[names[i]])
        elif slot["op"] == "addc":
            consts[i] = int(prem[names[i]].split(" + ")[1])
    return consts


def render(family, consts, names, order_index, **meta):
    """A problem in the VarTrace v1 row format under the given name map."""
    template = family["template"]
    prompt, target, answer = vt_task.render(template, consts, names, family["orders"][order_index])
    sol, vals = vt_task.solution_lines(template, consts, names)
    return {"prompt": prompt, "target": target, "answer": answer,
            "gold_lines": [[names[i], line, vals[i]] for i, line in sol],
            "all_values": {names[i]: v for i, v in enumerate(vals)}, "names": list(names), **meta}


def _rng(*key):
    return vt_task.rng_for("order-followup", *key)


def _draw(rng, pool, slots, base, allowed, banned=()):
    """Copy of ``base`` with ``slots`` refilled by distinct names of ``pool`` that satisfy allowed(slot, name).

    Names that stay in the other slots are not reused. Returns None when no assignment is found.
    """
    kept = {base[s] for s in range(len(base)) if s not in slots}
    free = [x for x in pool if x not in kept]
    for _ in range(2000):
        rng.shuffle(free)
        names, used = list(base), set()
        for s in slots:
            pick = next((x for x in free if x not in used and allowed(s, x)), None)
            if pick is None:
                break
            names[s] = pick
            used.add(pick)
        else:
            if tuple(names) not in banned:
                return names
    return None


def _parents(v1, per_family):
    by_family = defaultdict(list)
    for r in v1["G1"]:
        by_family[r["family_id"]].append(r)
    for fid in sorted(v1["families"]):
        for r in by_family[fid][:per_family]:
            yield fid, v1["families"][fid], r


# ------------------------------------------------------------------ next-variable choice

def cvc_names():
    return sorted(a + b + c for a in vt_task.CONS for b in vt_task.VOWELS for c in vt_task.CONS)


def novel_names(n=24):
    """Names of the VarTrace alphabet outside the 96-name pool. Fine-tuning never showed them."""
    pool = set(vt_task.name_pool())
    words = [w for w in cvc_names() if w not in pool]
    _rng("novel").shuffle(words)
    return sorted(words[:n])


def variant_maps(fid, family, families, parent, novel):
    """Four name maps for one parent.

    seen     a training map of the family, every name in a slot it held in training;
    rebind   a report map of v1: names of the family, none in a slot it held in training;
    foreign  names that fine-tuning used only in other families;
    novel    names outside the pool.
    """
    n = len(family["template"]["slots"])
    rng = _rng("variant", fid, parent)
    own = {x for m in family["train_maps"] for x in m}
    other = sorted({x for g, f in families.items() if g != fid for m in f["train_maps"] for x in m} - own)
    if len(other) < n or len(novel) < n:
        raise ValueError(f"{fid}: too few foreign or novel names")
    return {"seen": family["train_maps"][rng.randrange(TRAIN_MAPS)],
            "rebind": family["report_maps"][rng.randrange(len(family["report_maps"]))],
            "foreign": rng.sample(other, n), "novel": rng.sample(novel, n)}


def choice_sites(v1, encode, per_family=16, novel=None):
    """Sites where the solution must start the next line, and the problems they come from.

    Every Seen parent is rendered under the name maps of ``variant_maps``. A site is a line boundary of the
    reference solution. Its ``prefix`` is the prompt plus the reference lines so far, and the candidates are
    the continuations `` <name> =`` for every variable of the problem. ``encode`` maps text to token IDs
    without special tokens. A parent is dropped for all variants when a continuation does not tokenize as
    an extension of its prefix, so the variants stay paired.

    Candidate classes at a site:
      due         the variable the reference solution writes here;
      ready_path  another variable on the path whose operands are all written (a valid reordering);
      ready_off   a distractor whose operands are all written (true but not needed);
      early_path  a variable on the path with an operand that is not written yet;
      early_off   a distractor with an operand that is not written yet;
      written     a variable the prefix already defines.
    ``trained_here`` lists the unwritten candidates, other than the due one, whose name held the due slot
    in a training map. An old-position pull would favour these candidates over the others of their class.
    """
    families, novel = v1["families"], novel or novel_names()
    sites, problems, flow = [], [], Counter()
    for fid, family, r in _parents(v1, per_family):
        template = family["template"]
        path, _ = roles(template)
        trained = trained_slots(family)
        consts = consts_of(family, r, source_names(family, r))
        staged = []
        for variant, names in variant_maps(fid, family, families, r["parent_id"], novel).items():
            row = render(family, consts, names, r["order_index"], family_id=fid, parent_id=r["parent_id"],
                         tier=r["tier"], variant=variant, id=f"{r['parent_id']}/{variant}")
            prefix, written, local = row["prompt"], [], []
            for position, (name, line, _) in enumerate(row["gold_lines"]):
                slot = names.index(name)
                head = encode(prefix)
                if any(encode(f"{prefix} {x} =")[:len(head)] != head for x in names):
                    local = None
                    break
                cls = []
                for s in range(len(names)):
                    ready = all(a in written for a in template["slots"][s]["args"])
                    cls.append("written" if s in written else "due" if s == slot else
                               ("ready_" if ready else "early_") + ("path" if s in path else "off"))
                local.append(dict(
                    id=f"{row['id']}/p{position}", family_id=fid, parent_id=r["parent_id"], variant=variant,
                    position=position, slot=slot, prefix=prefix, names=list(names), classes=cls,
                    due_kind="given" if template["slots"][slot]["op"] == "const" else "computed",
                    trained_here=[s for s in range(len(names)) if cls[s] not in ("written", "due")
                                  and slot in trained.get(names[s], ())]))
                prefix += " " + line
                written.append(slot)
            if local is None:
                staged = None
                break
            staged.append((row, local))
        if staged is None:
            flow["dropped_tokenization"] += 1
            continue
        flow["parents"] += 1
        for row, local in staged:
            problems.append(row)
            sites.extend(local)
            flow["sites_" + row["variant"]] += len(local)
    return {"flow": dict(flow), "sites": sites, "rows": problems, "novel": novel,
            "sha256": vt_task.digest([sites, problems])}


# ------------------------------------------------------------------ Rebind ladder

def ladder(v1, path_ks=(0, 1, 2, 4), off_ks=(1, 3), per_family=16):
    """Rebind problems with exactly k displaced names, on the path or among the distractors.

    Start from the training map of a Seen problem. The names of k slots are replaced by names of the family
    that never held that slot in training. All other names stay in a slot they held. ``where`` says whether
    the k slots are on the path or off it. k = "all" displaces every slot, as the v1 Rebind probe does.
    Families without distractors have no off-path rows. ``incoming_slots`` gives, for every displaced slot,
    the number of slots the incoming name held in training.
    """
    out, flow = [], Counter()
    for fid, family, r in _parents(v1, per_family):
        path, off = roles(family["template"])
        trained = trained_slots(family)
        pool = sorted(trained)
        banned = {tuple(m) for m in family["train_maps"] + family["select_maps"] + family["report_maps"]}
        base = source_names(family, r)
        consts = consts_of(family, r, base)
        for where, k in [("path", k) for k in path_ks] + [("off", k) for k in off_ks] + [("path", "all")]:
            group = list(range(len(base))) if k == "all" else (path if where == "path" else off)
            size = len(group) if k == "all" else k
            if size > len(group):
                flow[f"skipped_{where}_k{k}"] += 1
                continue
            rng = _rng("ladder", r["parent_id"], where, k)
            slots = sorted(rng.sample(group, size))
            names = base if not slots else _draw(rng, pool, slots, base, lambda s, x: s not in trained[x], banned)
            if names is None:
                flow[f"no_map_{where}_k{k}"] += 1
                continue
            out.append(render(family, consts, names, r["order_index"], family_id=fid, parent_id=r["parent_id"],
                              tier=r["tier"], where=where, k=k, displaced=slots,
                              incoming_slots=[len(trained[names[s]]) for s in slots],
                              id=f"{r['parent_id']}/{where}/k{k}"))
            flow[f"{where}_k{k}"] += 1
    return {"flow": dict(flow), "rows": out, "sha256": vt_task.digest(out)}


# ------------------------------------------------------------------ fixed versus rotating names

def split_design(families):
    """Name maps of the split training run.

    Every family with n slots gets n fixed and n rotating names. No name is shared between families.
    In map m, slot s holds its fixed name when s + m is even. Otherwise it holds rotating name s in maps
    0, 1, 4 and 5 and rotating name s - 1 in maps 2, 3, 6 and 7. So every fixed name appears in four maps
    and always in one slot. Every rotating name appears in four maps, twice in each of two adjacent slots.
    Both kinds have the same number of training maps, and every slot is filled by its fixed name in half
    of the maps.
    """
    words = cvc_names()
    _rng("split-names").shuffle(words)
    out, at = {}, 0
    for fid in sorted(families):
        n = len(families[fid]["template"]["slots"])
        fixed, rotating = words[at:at + n], words[at + n:at + 2 * n]
        at += 2 * n
        maps = [[fixed[s] if (s + m) % 2 == 0 else rotating[s if (m // 2) % 2 == 0 else (s - 1) % n]
                 for s in range(n)] for m in range(TRAIN_MAPS)]
        held, uses = defaultdict(set), Counter()
        for names in maps:
            if len(set(names)) != n:
                raise ValueError(f"{fid}: a split map repeats a name")
            for s, x in enumerate(names):
                held[x].add(s)
                uses[x] += 1
        if any(held[x] != {s} for s, x in enumerate(fixed)) or any(len(held[x]) != 2 for x in rotating) \
                or set(uses.values()) != {4}:
            raise ValueError(f"{fid}: the split design is unbalanced")
        out[fid] = dict(fixed=fixed, rotating=rotating, maps=maps, held={k: sorted(v) for k, v in held.items()})
    if at > len(words) or len({x for d in out.values() for x in d["fixed"] + d["rotating"]}) != at:
        raise ValueError("Names are shared between families")
    return out


def split_training(v1, designs):
    """Training rows of the split run: the v1 rows under the split maps. Problems and order are unchanged."""
    out = {}
    for rid, r in v1["train"].items():
        family = v1["families"][r["family_id"]]
        names = designs[r["family_id"]]["maps"][r["name_mapping_index"]]
        new = render(family, consts_of(family, r, source_names(family, r)), names, r["order_index"])
        if new["answer"] != r["answer"] or [g[2] for g in new["gold_lines"]] != [g[2] for g in r["gold_lines"]]:
            raise ValueError(rid)
        out[rid] = {**r, **{k: new[k] for k in ("prompt", "target", "gold_lines", "all_values")},
                    "name_mapping_sha256": vt_task.digest(names)}
    return out


def split_probes(v1, designs, per_family=16):
    """Probes for the split run. Each Seen parent appears under up to six name maps.

    seen            a training map of the split run;
    swap_fixed      two path slots that hold fixed names exchange them;
    fresh_fixed     the same two slots get rotating names that are absent from the map and never held them;
    swap_rotating   two path slots that hold rotating names exchange them;
    fresh_rotating  the same two slots get rotating names that are absent from the map and never held them;
    all_moved       every slot gets a name of the family that never held it.
    In all arms except the last, every name outside the two slots stays where training put it.
    """
    out, flow = [], Counter()
    for fid, family, r in _parents(v1, per_family):
        d = designs[fid]
        held = {k: set(v) for k, v in d["held"].items()}
        banned = {tuple(m) for m in d["maps"]}
        path, _ = roles(family["template"])
        consts = consts_of(family, r, source_names(family, r))
        rng = _rng("split-probe", r["parent_id"])
        base = d["maps"][rng.randrange(TRAIN_MAPS)]
        absent = [x for x in d["rotating"] if x not in base]
        arms = {"seen": base}
        for kind in ("fixed", "rotating"):
            group = [s for s in path if (base[s] in d["fixed"]) == (kind == "fixed")]
            pairs = [(a, b) for i, a in enumerate(group) for b in group[i + 1:]
                     if a not in held[base[b]] and b not in held[base[a]]]
            rng.shuffle(pairs)
            for a, b in pairs:
                fresh = _draw(rng, absent, [a, b], base, lambda s, x: s not in held[x], banned)
                if fresh is not None:
                    swap = list(base)
                    swap[a], swap[b] = base[b], base[a]
                    arms["swap_" + kind], arms["fresh_" + kind] = swap, fresh
                    break
            else:
                flow["no_pair_" + kind] += 1
        arms["all_moved"] = _draw(rng, d["fixed"] + d["rotating"], list(range(len(base))), base,
                                  lambda s, x: s not in held[x], banned)
        for arm, names in arms.items():
            if names is None:
                flow["no_map_" + arm] += 1
                continue
            out.append(render(family, consts, names, r["order_index"], family_id=fid, parent_id=r["parent_id"],
                              tier=r["tier"], arm=arm, id=f"{r['parent_id']}/{arm}",
                              displaced=[s for s in range(len(base)) if names[s] != base[s]]))
            flow[arm] += 1
    return {"flow": dict(flow), "rows": out, "sha256": vt_task.digest(out)}
