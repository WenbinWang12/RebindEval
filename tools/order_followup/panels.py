"""Frozen name interventions. Only the gold prefix is exposed in the choice task."""
from collections import Counter
from functools import lru_cache
import re

from . import probes


def replace_word(text, old, new):
    return re.sub(r"\b"+re.escape(old)+r"\b", new, text)


def one_name(v1, original, encode):
    """Counterfactuals changing one slot throughout a prefix.

    In the due test change the reference name only. In the lure test the due
    name is fixed and the exact same competing slot changes name. Choose the
    early candidate first when possible. In both variants that competitor is
    in an unseen slot. Match number of training maps in this family, surface
    token lengths and prefix length. No model predictions enter selection.
    """
    sites, flow = [], Counter()
    fams = v1["families"]
    trained = {fid: probes.trained_slots(f) for fid, f in fams.items()}
    freq = {fid: Counter(n for m in f["train_maps"] for n in m) for fid, f in fams.items()}
    pool = sorted(set().union(*(set(x) for x in trained.values())))

    @lru_cache(None)
    def lengths(name):
        return tuple(len(encode(x+name+" =")) for x in (" ", "\n"))

    for site in original["sites"]:
        variant = site["variant"]
        if variant not in ("seen", "rebind"):
            continue
        f, names, due = site["family_id"], site["names"], site["slot"]
        held, counts = trained[f], freq[f]
        prefix = site["prefix"]
        rng = probes._rng("single", site["id"])
        own = sorted(set(held)-set(names))
        rng.shuffle(own)
        n = len(encode(prefix))

        def swap(s, x, tag, new):
            text = replace_word(prefix, names[s], x)
            if lengths(x) != lengths(names[s]) or len(encode(text)) != n:
                return None
            m = list(names)
            m[s] = x
            head = encode(text)
            if any(encode(text+" "+name+" =")[:n] != head for name in m):
                return None
            return dict(site, prefix=text, names=m, id=site["id"]+"/"+tag, variant=tag,
                        changed_slot=s, trained_here=[i for i, y in enumerate(m)
                            if site["classes"][i] not in ("written", "due") and due in held.get(y, ())],
                        frequency=counts[x], **new)

        if variant == "seen":
            foreign = sorted(set(pool)-set(held))
            novel = list(original["novel"])
            rng.shuffle(foreign)
            rng.shuffle(novel)
            options = dict(due_seen=[names[due]], due_rebind=[x for x in own if due not in held[x]],
                           due_foreign=foreign, due_novel=novel)
            paired = []
            for tag, choices in options.items():
                chosen = next((r for x in choices if (r := swap(due, x, tag, {})) is not None), None)
                if chosen is None:
                    break
                paired.append(chosen)
            if len(paired) == 4:
                sites.extend(paired)
                flow["due_pairs"] += 1
            else:
                flow["unmatched_due"] += 1
        else:
            candidates = [i for i, c in enumerate(site["classes"]) if c not in ("due", "written")]
            rng.shuffle(candidates)
            candidates.sort(key=lambda i: not site["classes"][i].startswith("early"))
            pair = None
            for slot in candidates:
                # Neither label may have occupied the competing slot in training.
                eligible = [x for x in own if slot not in held[x] and lengths(x)==lengths(names[slot])]
                options = [(x, y) for x in eligible if due in held[x] for y in eligible
                           if due not in held[y] and counts[x] == counts[y]]
                for x, y in options:
                    pair = [swap(slot, name, tag, {"lure_class": site["classes"][slot]})
                            for name, tag in [(x, "lure_old"), (y, "lure_control")]]
                    if all(pair):
                        break
                if pair and all(pair):
                    break
            if pair and all(pair):
                sites.extend(pair)
                flow["lure_pairs"] += 1
            else:
                flow["unmatched_lure"] += 1
    return sites, dict(flow)


def make(v1, tokenizer, per_family=16):
    def encode(s):
        tokens = tokenizer.encode(s, add_special_tokens=False)
        return tokens.ids if hasattr(tokens, "ids") else tokens
    ch = probes.choice_sites(v1, encode, per_family=per_family)
    single, flow = one_name(v1, ch, encode)
    if not flow.get("due_pairs") or not flow.get("lure_pairs"):
        raise ValueError("No paired single-name sites")
    ladder = probes.ladder(v1, per_family=per_family)
    rows = list(ladder["rows"])
    parents = {r["parent_id"] for r in rows if r["k"] == 0}
    for r in ch["rows"]:
        if r["variant"] == "novel" and r["parent_id"] in parents:
            rows.append(dict(r, where="all", k="novel"))
    sites = ch["sites"] + single
    for items in (sites, rows):
        if len(items) != len({r["id"] for r in items}):
            raise ValueError("Duplicate site or problem")
    return dict(sites=sites, ladder=rows, flow={"maps": ch["flow"], "single": flow,
                "ladder": ladder["flow"], "novel": len(rows)-len(ladder["rows"])},
                sha256=probes.vt_task.digest([sites, rows]))
