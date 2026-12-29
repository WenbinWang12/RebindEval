"""VarTrace 2 x 2 current-vs-history crossover, shared by endpoints and local probes.

Every parent has target and negative-control pairs on identical slot geometry,
two complementary backgrounds and both current assignments c. Both mirrors see
identical test texts. h=+1 on mirror 1, where x, rather than y, rotated in
training. For the target only, this implies prior exposure at the due slot.
C/H/I from a single call are contributions; average both mirrors equally.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
import re

from . import infer, mixed_data, order, probes, target_decode, target_panel

vt = probes.vt_task
VERSION = "current-history-grid-v1"
KINDS = ("target", "neutral")
PER_PARENT = 8


def _geometries(tpl, designs, encode):
    """A path variable is ready now but was unready at an unrelated probe.
    Its competitor is still unready now. Only the rotating target name
    ever held the due slot. Neither pair has ever occupied the competitor.
    """
    slots, path = tpl["slots"], vt.closure(tpl)
    n = len(slots)
    choices = defaultdict(list)
    rng = vt.rng_for(VERSION, "geometry", tpl["family"])

    @lru_cache(None)
    def lengths(s):
        return tuple(len(encode(" " + d["fixed"][s] + " =")) for d in designs)

    for pos, due in enumerate(path):
        s = (due - 1) % n
        earlier = [j for j in range(pos) if path[j] != s
                   and set(slots[due]["args"]) - set(path[:j])]
        if not earlier:
            continue
        for t in path[pos + 1:]:
            if t == s or not set(slots[t]["args"]) - set(path[:pos]):
                continue
            for u in range(n):
                if u in (s, due, t) or (u + 1) % n in (due, t):
                    continue
                score = sum(abs(a - b) for a, b in zip(lengths(s), lengths(u)))
                choices[pos, t].append((score, (pos, due, s, t, u, earlier[-1])))
    # One vote per geometry of the two current variables, independent of
    # number of feasible controls. Prefer controls of the same token length.
    out = []
    for opts in choices.values():
        best = min(k for k, _ in opts)
        group = [g for k, g in opts if k == best]
        rng.shuffle(group)
        out.append(group)
    rng.shuffle(out)
    return out


def _history(ds, k, due, t, earlier, kind):
    pair = [d["fixed"][k] for d in ds]
    audit = []
    for m, d in enumerate(ds):
        maps = d["maps"]
        held = [d["held"][w] for w in pair]
        expected = [{k}, {k}]
        expected[1-m].add((k + 1) % len(d["fixed"]))
        counts = [sum(w in z for z in maps) for w in pair]
        co = sum(all(w in z for w in pair) for z in maps)
        if ([set(h) for h in held] != expected or counts != [4, 4]
                or t in set.union(*expected)
                or (kind == "target" and (due not in held[1-m] or due in held[m]
                                         or earlier in set.union(*expected)))
                or (kind == "neutral" and due in set.union(*expected))):
            raise ValueError("Invalid mirrored name history")
        audit.append(dict(held=held, exposure_maps=counts, joint_maps=co))
    if audit[0]["joint_maps"] != audit[1]["joint_maps"]:
        raise ValueError("Different co-occurrence across mirrors")
    return pair, audit


def _tail_info(prefix, pair, encode):
    head = encode(prefix)
    tails = []
    for w in pair:
        ids = encode(prefix + " " + w + " =")
        if not head or ids[:len(head)] != head or len(ids) <= len(head):
            raise ValueError("Noncompositional prefix tokenization")
        tails.append(ids[len(head):])
    fork = next((j for j, (x, y) in enumerate(zip(*tails)) if x != y), None)
    if fork is None:
        raise ValueError("Names lack a divergent token")
    return dict(prefix=len(head), lengths=list(map(len, tails)), fork=fork)


def _one_parent(fid, fam, ds, consts, oi, pid, geom, encode):
    pos, due, s, t, u, earlier = geom
    tpl = fam["template"]
    slots, path = tpl["slots"], vt.closure(tpl)
    if (len({s, due, t, u}) != 4 or path[pos] != due or t not in path[pos+1:]
            or not 0 <= earlier < pos or set(slots[due]["args"]) - set(path[:pos])
            or not set(slots[t]["args"]) - set(path[:pos])
            or not set(slots[due]["args"]) - set(path[:earlier])):
        raise ValueError("Broken readiness or path geometry")
    out = []
    for kind, k in zip(KINDS, (s, u)):
        (x, y), audit = _history(ds, k, due, t, path[earlier], kind)
        for bg, d in enumerate(ds):
            names = d["fixed"].copy()
            # Reserve both pairs in both conditions. The same two displaced
            # backgrounds fill s and u. Neither filler has ever occupied due.
            names[s], names[u] = d["fixed"][t], ds[1-bg]["fixed"][t]
            for c in (1, -1):
                names[due], names[t] = (x, y) if c == 1 else (y, x)
                if len(set(names)) != len(names):
                    raise ValueError("Duplicate names")
                r = probes.render(fam, consts, names, oi)
                forced = "".join(" " + line for _, line, _ in r["gold_lines"][:pos])
                prefix = r["prompt"] + forced
                old = r["prompt"] + "".join(" " + line for _, line, _ in r["gold_lines"][:earlier])
                if (not order.valid(r, r["target"]) or not r["target"].startswith(forced)
                        or r["gold_lines"][pos][0] != names[due]
                        or {x, y}.intersection(order.NAME.findall(forced))
                        or probes.consts_of(fam, r, names) != consts):
                    raise ValueError("Inconsistent forced prefix or task")
                info = _tail_info(prefix, (x, y), encode)
                if kind == "target":
                    _tail_info(old, (x, y), encode)
                r.update(id=f"{pid}/{kind}/b{bg}/c{c:+}", family_id=fid, parent_id=pid,
                         kind=kind, background=bg, c=c, x=x, y=y, pos=pos, due=due, t=t,
                         s=s, u=u, order_index=oi, earlier=earlier, earlier_prefix=old,
                         forced=forced, prefix=prefix, history=audit, tokens=info)
                out.append(r)
            a, b = out[-2:]
            swap = re.compile(r"\b(" + x + "|" + y + r")\b")
            if (a["forced"] != b["forced"] or a["answer"] != b["answer"]
                    or any(swap.sub(lambda m: y if m[0] == x else x, a[field]) != b[field]
                           for field in ("prompt", "target"))):
                raise ValueError("Unexpected change outside c swap")
            length_ok = a["tokens"] == b["tokens"] and len(set(a["tokens"]["lengths"])) == 1
            for r in (a, b):
                r["match"] = dict(length_matched=length_ok)
    for a, b in zip(out[:4], out[4:]):
        if (a["forced"] != b["forced"] or a["answer"] != b["answer"]
                or [i for i, (x, y) in enumerate(zip(a["names"], b["names"])) if x != y] != sorted((t, due))):
            raise ValueError("Target/neutral mismatch")
        for r in (a, b):
            r["match"]["pair_lengths_matched"] = a["tokens"]["lengths"] == b["tokens"]["lengths"]
    return out


def _packet(rows, per_family, excluded):
    if (not rows or len(rows) % PER_PARENT or len(set(r["id"] for r in rows)) != len(rows)
            or len({r["prompt"] for r in rows}) != len(rows)):
        raise ValueError("Empty, duplicate or incomplete grid")
    by_family = {}
    for fid in sorted({r["family_id"] for r in rows}):
        group = [r for r in rows if r["family_id"] == fid]
        if len(group) != per_family * PER_PARENT:
            raise ValueError("Incomplete family")
        by_family[fid] = dict(
            parents=per_family, prompts=len(group), positions=sorted({r["pos"] for r in group}),
            length_matched_parents={k:len({r["parent_id"] for r in group
                                          if r["kind"] == k and r["match"]["length_matched"]})
                                    for k in KINDS},
            joint_maps={k:sorted({r["history"][0]["joint_maps"] for r in group if r["kind"] == k})
                        for k in KINDS},
            control_lengths_matched=sum(r["match"]["pair_lengths_matched"] for r in group))
    return dict(rows=rows, sha256=vt.digest(rows),
                audit=dict(version=VERSION, by_family=by_family, excluded=excluded, per_family=per_family,
                           prompts=len(rows), families=len(by_family), parents=len(rows)//PER_PARENT,
                           h="mirror 1 gives x rotating history, mirror 0 gives y; only target held due",
                           joint_maps_denominator=8, maps_per_name=4, parents_source=target_panel.VERSION))


def _assemble(families, encode, per_family):
    if not isinstance(per_family, int) or per_family < 1:
        raise ValueError("Need positive parent count")
    history = [mixed_data.design(families, m) for m in (0, 1)]
    rows, excluded = [], []
    for fid, fam in sorted(families.items()):
        ds = [h[fid] for h in history]
        tpl = fam["template"]
        choices = _geometries(tpl, ds, encode)
        if not choices:
            excluded.append(fid)
            continue
        banned = target_panel._banned(fid, tpl)
        parents = target_panel._fresh(fid, tpl, banned, per_family)
        orders = [3*i % 8 for i in range(per_family)]
        vt.rng_for(target_panel.VERSION, "orders", fid).shuffle(orders)
        for i, consts in enumerate(parents):
            group = choices[i % len(choices)]
            geom = group[(i // len(choices)) % len(group)]
            pid = f"{fid}-fresh-{i:03d}"
            rows.extend(_one_parent(fid, fam, ds, consts, orders[i], pid, geom, encode))
    return _packet(rows, per_family, excluded)


def build(v1, tokenizer, per_family=16):
    families = v1["families"]
    raw = (json.dumps(dict(families=families), indent=1, sort_keys=True) + "\n").encode()
    if hashlib.sha256(raw).hexdigest() != probes.FILES["eval_plan.json"]:
        raise ValueError("Require frozen VarTrace eval_plan")
    def encode(text):
        tokens = tokenizer.encode(text, add_special_tokens=False)
        return getattr(tokens, "ids", tokens)
    return _assemble(families, encode, per_family)


def small(panel, per_family=2):
    """Take complete parents from the fixed panel before observing any outcomes."""
    if not 1 <= per_family <= panel["audit"]["per_family"]:
        raise ValueError("Unexpected subset size")
    allowed = defaultdict(set)
    rows = []
    for r in panel["rows"]:
        keep = allowed[r["family_id"]]
        if len(keep) < per_family:
            keep.add(r["parent_id"])
        if r["parent_id"] in keep:
            rows.append(r)
    return _packet(rows, per_family, panel["audit"]["excluded"])

def _forks(model, tokenizer, rows, batch):
    """Rank both first differing tokens against the full vocabulary."""
    import torch
    result = []
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with torch.inference_mode():
        for off in range(0, len(rows), batch):
            inputs, targets = [], []
            for r in rows[off:off+batch]:
                ids = [tokenizer.encode(r["prefix"]+" "+r[k]+" =", add_special_tokens=False)
                       for k in ("x", "y")]
                at = r["tokens"]["prefix"] + r["tokens"]["fork"]
                if ids[0][:at] != ids[1][:at] or ids[0][at] == ids[1][at]:
                    raise ValueError("Changed token fork")
                inputs.append(ids[0][:at])
                targets.append([x[at] for x in ids])
            cap = max(map(len, inputs))
            ids = torch.tensor([x+[pad]*(cap-len(x)) for x in inputs], device=model.device)
            last = torch.tensor([len(x)-1 for x in inputs], device=model.device)
            mask = (torch.arange(cap, device=model.device)[None, :] <= last[:, None]).long()
            hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            logits = model.lm_head(hidden[torch.arange(len(inputs),device=model.device),last]).float()
            val = logits.gather(1,torch.tensor(targets,device=model.device))
            greater = (logits[:,None] > val[:,:,None]).sum(-1)
            equal = (logits[:,None] == val[:,:,None]).sum(-1)
            lp = logits.log_softmax(-1)
            entropy = -(lp * lp.exp()).sum(-1)
            if not (torch.isfinite(val).all() and torch.isfinite(entropy).all()):
                raise ValueError("Nonfinite token comparison")
            for tok, pair, rank, ties, ent in zip(targets,val.tolist(),greater.tolist(),
                                                   equal.tolist(),entropy.tolist(),strict=True):
                result.append(dict(tokens=tok, delta=pair[0]-pair[1], entropy=ent, ties=ties,
                                   ranks=[g+(e+1)/2 for g,e in zip(rank,ties)]))
    return result


def _mean(values):
    return math.fsum(values)/len(values)


def summarize(rows):
    """Pair before averaging. Give each family, parent, background and c equal weight.
    Each input contains exactly one mirror. Later average the two mirrors.
    """
    if (not rows or len({r["id"] for r in rows}) != len(rows)
            or len({r["h"] for r in rows}) != 1):
        raise ValueError("Missing, repeated or mixed mirror results")
    groups = defaultdict(list)
    for r in rows:
        groups[r["family_id"], r["parent_id"]].append(r)
    expected = {(k, bg, c) for k in KINDS for bg in (0, 1) for c in (-1, 1)}
    raw = defaultdict(lambda: defaultdict(list))
    for (fid, pid), group in groups.items():
        if len(group) != PER_PARENT or {(r["kind"],r["background"],r["c"]) for r in group} != expected:
            raise ValueError("Incomplete parent "+pid)
        for r in group:
            prefix = "neutral_" if r["kind"] == "neutral" else ""
            for field, value in r["metrics"].items():
                if not math.isfinite(value):
                    raise ValueError("Nonfinite "+field)
                raw[fid][prefix+field].append(value)
    by_family = {f:{k:_mean(v) for k,v in table.items()} for f,table in sorted(raw.items())}
    keys = next(iter(by_family.values())).keys()
    if any(table.keys() != keys for table in by_family.values()):
        raise ValueError("Changed metrics across families")
    pooled = {k:_mean([t[k] for t in by_family.values()]) for k in keys}
    for table in [pooled, *by_family.values()]:
        for p in ("", "neutral_"):
            for effect, sign in (("aligned",1),("conflict",-1)):
                if not math.isclose(table[p+effect],table[p+"C"]+sign*table[p+"H"],abs_tol=1e-9):
                    raise ValueError("Grid identity failed")
    return dict(pooled=pooled, by_family=by_family)


def _check_score(r, scores, pair_only):
    lp, lengths = scores["logp"], scores["lengths"]
    if (scores["id"] != r["id"] or len(lp) != (2 if pair_only else len(r["names"]))
            or len(lengths) != len(lp) or min(lengths) < 1
            or any(not math.isfinite(v) or v > 1e-5 for v in lp)):
        raise ValueError("Bad candidate score "+r["id"])
    return lp


def _record(r, mirror, score, pred=None, fork=None, earlier=None):
    h, c = 2*mirror-1, r["c"]
    lp = _check_score(r, score, pred is None)
    ix = [0,1] if pred is None else [r["names"].index(r[k]) for k in ("x","y")]
    if [score["lengths"][j] for j in ix] != r["tokens"]["lengths"]:
        raise ValueError("Candidate lengths changed")
    z = lp[ix[0]]-lp[ix[1]]
    # Multiply condition-specific observations by two so the mean over the
    # two c values equals the conditional mean. A zero here is a weight.
    weights = {"aligned":1+c*h, "conflict":1-c*h}
    m = dict(C=c*z,H=h*z,I=c*h*z,intercept=z,aligned=weights["aligned"]*c*z,
             conflict=weights["conflict"]*c*z,signed_rank=100*((c*z>0)-(c*z<0)),
             unready_top=100*(float(c*z<0)+0.5*(z==0)),pair_tie=100.*(z==0),
             due_logp=lp[ix[int(c<0)]],unready_logp=lp[ix[int(c>0)]])
    result = {k:r[k] for k in ("id","family_id","parent_id","kind","background","c","match",
                                  "due","t","x","y","pos","earlier")}
    result.update(h=h,z=z,logp=lp,lengths=score["lengths"],metrics=m)
    if pred is None:
        return result
    if pred["id"] != r["id"]:
        raise ValueError("Wrong generated trajectory")
    if r["kind"] == "target":
        prev = _check_score(r, earlier, True)
        earlier_z = prev[0]-prev[1]
        result["earlier_logp"] = prev
        m.update(earlier_H=h*earlier_z, earlier_C=c*earlier_z,
                 H_minus_earlier=h*(z-earlier_z))
    # Re-score the complete solution. The generator saw the gold prefix and
    # returns only the newly generated suffix, so its own flags are discarded.
    seen = target_decode._full(r,r["forced"],pred)
    head = target_decode.HEAD.match(pred["generated_text"])
    name = head[1] if head else None
    due, t = r["due"], r["t"]
    result.update(baseline=seen,native_name=name,fork=fork)
    unnormalized = [math.exp(v-max(lp)) for v in lp]
    prob = [p/math.fsum(unnormalized) for p in unnormalized]
    rank = lambda j: 1+sum(v>lp[j] for v in lp)+.5*(lp.count(lp[j])-1)
    m.update(fork_H=h*fork["delta"],fork_C=c*fork["delta"],fork_entropy=fork["entropy"],
             fork_due_rank=fork["ranks"][int(c<0)],fork_unready_rank=fork["ranks"][int(c>0)],
             fork_tie=100.*(fork["delta"]==0), due_rank=rank(due), unready_rank=rank(t),
             candidate_entropy=-math.fsum(p*math.log(p) for p in prob if p),
             candidate_top_prob=100.*max(prob),
             unready_top_all=100.*(lp[t]==max(lp))/lp.count(max(lp)))
    dec = {k:100.*seen[k] for k in ("valid","answer","early_false","unknown_false",
                                      "ready_false","no_false_invalid")}
    dec.update(choose_due=100.*(name==r["names"][due]),choose_unready=100.*(name==r["names"][t]),
               choose_other=100.*(name not in (r["x"],r["y"])),missing_head=100.*(name is None))
    m.update(dec)
    for label,w in weights.items():
        m.update({k+"_"+label:w*v for k,v in dec.items()})
    return result


def evaluate(model, tokenizer, panel, mirror, batch=32, decode=False):
    """Score an HF causal model in eval mode and restore its original train flag.

    Fast mode scores only the x,y strings. Endpoints additionally score every
    name, rank divergent tokens, probe earlier prefixes, and decode greedily
    for at most 256 new tokens from the same reference prefix.
    """
    if mirror not in (0,1) or batch < 1 or not panel["rows"]:
        raise ValueError("Invalid grid evaluation arguments")
    rows = panel["rows"]
    def pair(r, early=False):
        return dict(id=r["id"],prefix=r["earlier_prefix" if early else "prefix"],
                    names=[r["x"],r["y"]])
    was_training = model.training
    model.eval()
    try:
        scores = infer.continuations(model,tokenizer,rows if decode else [pair(r) for r in rows],batch)
        if decode:
            control = [pair(r,True) for r in rows if r["kind"] == "target"]
            earlier = {s["id"]:s for s in infer.continuations(model,tokenizer,control,batch)}
            forks = _forks(model,tokenizer,rows,batch)
            greedy = infer.generate(model,tokenizer,[dict(r,prompt=r["prefix"]) for r in rows],batch)
            results = [_record(r,mirror,s,g,f,earlier.get(r["id"]))
                       for r,s,g,f in zip(rows,scores,greedy,forks,strict=True)]
        else:
            results = [_record(r,mirror,s) for r,s in zip(rows,scores,strict=True)]
        return dict(sha256=panel["sha256"],mirror=mirror,rows=results,**summarize(results))
    finally:
        model.train(was_training)

