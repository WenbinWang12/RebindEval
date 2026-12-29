"""Fresh parent panel for blocking one unready variable versus a placebo.

The model, optimizer and training seed are deliberately absent from site selection.
Each held-out parent is one unit, observed on both complementary backgrounds and
with both mirror names. All rows have the same task format as the v1 mirror panel.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json

from . import mixed_data, panels, probes

vt = probes.vt_task
VERSION = "targeted-fresh-v1"
WORDS = ("x", "y")


def _key(c):
    return tuple(sorted(c.items()))


def _banned(fid, tpl):
    """Replay vt_generate's original 256 train + 64 dev parents and its 16 CFs.

    Includes the unused dev split. Reject even a match under a different order.
    No large training file is required to reconstruct the exclusion set.
    """
    rng = vt.rng_for("parents", tpl["family"])
    original, seen = {}, set()
    while len(original) < 320:
        c = vt.instantiate(tpl, rng)
        if _key(c) not in seen:
            seen.add(_key(c))
            original[f"{fid}-p{len(original):03d}"] = c
    train = list(original)[:256]
    ranked = sorted(train, key=lambda pid: vt.digest([f"vt-parent-subset-{fid}", pid]))
    path, q = vt.closure(tpl), tpl["query"]
    for pid in ranked[:16]:
        c = original[pid]
        need = [i for i in path if i in c]
        rng = vt.rng_for("cf", pid)
        for _ in range(1000):
            s = rng.choice(need)
            val = rng.randrange(vt.MOD) if tpl["slots"][s]["op"]=="const" else rng.randrange(1, vt.MOD)
            new = dict(c)
            new[s] = val
            if val != c[s] and vt.evaluate(tpl,new)[q] != vt.evaluate(tpl,c)[q]:
                seen.add(_key(new))
                break
        else:
            raise ValueError("Could not reconstruct CF "+pid)
    return seen


def _fresh(fid,tpl,banned,n):
    rng = vt.rng_for(VERSION, "constants", fid)
    used = set(banned)
    for _ in range(n):
        for _ in range(10000):
            c = vt.instantiate(tpl,rng)
            if _key(c) not in used:
                used.add(_key(c))
                yield c
                break
        else:
            raise ValueError("Insufficient fresh parents "+fid)


def _geometries(fam, designs, encode):
    """Keep on-path t, prefer on-path u, then displace u in both mirrors.

    The placebo comes from a distinct source j, using the unused counterpart
    of its background name. It never occupied due, even in the opposite mirror.
    Tiny templates may only permit u's own name. This fallback is recorded.
    """
    tpl = fam["template"]
    slots = tpl["slots"]
    path = vt.closure(tpl)
    n = len(slots)

    @lru_cache(None)
    def pieces(x):
        return tuple(len(encode(pre+x+" =")) for pre in (" ","\n"))

    options = []
    for pos,due in enumerate(path):
        s = (due-1)%n
        early = [z for z in range(n) if z not in (s,due)
                 and z not in path[:pos] and set(slots[z]["args"]).difference(path[:pos])]
        for t in early:
            if t not in path:
                continue
            for u in early:
                if u == t:
                    continue
                # Fixed j holds j; rotating j holds j and (j+1) mod n.
                sources = [j for j in range(n) if j not in (s,t,u,due)
                           and (j+1)%n not in (due,u)]
                for j in sources or [None]:
                    pair = [d["fixed"][s] for d in designs]
                    placebo = [designs[1-b]["fixed"][j] if j is not None else designs[b]["fixed"][u]
                               for b in (0,1)]
                    a,b = slots[t],slots[u]
                    rank = (int(u not in path),int(j is None))
                    score = (int(a["op"]!=b["op"]),abs(len(a["args"])-len(b["args"])),
                             sum(pieces(x)!=pieces(y) for x in pair for y in placebo),
                             abs(len(set(a["args"])-set(path[:pos]))-len(set(b["args"])-set(path[:pos]))))
                    options.append((rank,score,(pos,due,s,t,u,j)))
    if not options:
        return []
    # Rotate target positions across parents. Within each position choose the
    # closest feasible placebo. Both directions are eligible under ties.
    tier = min(r for r,_,_ in options)
    groups = defaultdict(list)
    for r,score,geometry in options:
        if r==tier:
            groups[geometry[0]].append((score,geometry))
    rng = vt.rng_for(VERSION,"geometry",tpl["family"])
    out = []
    for pos,opts in sorted(groups.items()):
        best = min(score for score,_ in opts)
        tied = [g for score,g in opts if score==best]
        rng.shuffle(tied)
        out.append(tied)
    rng.shuffle(out)
    return out


def _quad(fid, fam, designs, c, oi, pid, geometry, encode):
    pos,due,s,t,u,j = geometry
    tpl = fam["template"]
    path = vt.closure(tpl)
    slots = tpl["slots"]
    if (len({s,t,u,due})!=4 or path[pos]!=due or t not in path or
            any(z in path[:pos] or not set(slots[z]["args"]).difference(path[:pos]) for z in (t,u))):
        raise ValueError("Bad target or placebo "+pid)
    out = []
    x,y = [d["fixed"][s] for d in designs]
    for bg,d in enumerate(designs):
        names = d["fixed"].copy()
        names[s] = names[t]
        if j is not None:
            names[u] = designs[1-bg]["fixed"][j]
        for k, a in zip(WORDS,(x,y)):
            names[t] = a
            if len(set(names))!=len(names):
                raise ValueError("Duplicate name "+pid)
            match_roles = []
            for m,history in enumerate(designs):
                h = history["held"]
                old = k==("y","x")[m]
                if (set(h[a])!=({s,due} if old else {s}) or due in h[names[u]]
                        or (u in h[names[u]])!=(j is None)
                        or sum(a in z for z in history["maps"])!=4
                        or sum(names[u] in z for z in history["maps"])!=4):
                    raise ValueError("Unbalanced or invalid training history "+pid)
                match_roles.append(len(h[a])==len(h[names[u]]))
            row=probes.render(fam,c,names,oi)
            forced="".join(" "+line for _,line,_ in row["gold_lines"][:pos])
            prefix=row["prompt"]+forced
            head=encode(prefix)
            lengths=[]
            for name in names:
                tail=encode(prefix+" "+name+" =")
                if not head or tail[:len(head)]!=head or len(tail)==len(head):
                    raise ValueError("Token boundary mismatch "+pid)
                lengths.append(len(tail)-len(head))
            match = dict(u_displaced=j is not None, both_on_path=u in path,
                         same_operation=slots[t]["op"]==slots[u]["op"],
                         same_arity=len(slots[t]["args"])==len(slots[u]["args"]),
                         same_length=lengths[t]==lengths[u],same_role_count=match_roles,
                         target_tokens=lengths[t],placebo_tokens=lengths[u],prefix_tokens=len(head))
            row.update(id=f"{pid}/b{bg}/{k}",family_id=fid,parent_id=pid,background=bg,word=k,
                       pos=pos,due=due,s=s,t=t,u=u,placebo_origin=j,order_index=oi,
                       forced=forced,prefix=prefix,match=match)
            out.append(row)
        left,right=out[-2:]
        if (left["forced"]!=right["forced"] or left["answer"]!=right["answer"]
                or any(panels.replace_word(left[field],x,y)!=right[field] for field in ("prompt","target"))):
            raise ValueError("Unexpected difference outside the swapped name "+pid)
        for row in (left,right):
            row["match"]["xy_equal_length"] = all(left["match"][z]==right["match"][z]
                                                  for z in ("target_tokens","prefix_tokens"))
    return out


def _assemble(families, encode, per_family):
    ds = [mixed_data.design(families,m) for m in (0,1)]
    rows, audit = [], dict(version=VERSION,per_family=per_family,by_family={},excluded=[])
    for fid,fam in sorted(families.items()):
        designs=[d[fid] for d in ds]
        choices = _geometries(fam,designs,encode)
        if not choices:
            audit["excluded"].append(fid)
            continue
        banned=_banned(fid,fam["template"])
        gen=list(_fresh(fid,fam["template"],banned,per_family))
        # Preserve G1's order distribution, but decorrelate it from geometry.
        orders=[(3*i)%8 for i in range(per_family)]
        vt.rng_for(VERSION,"orders",fid).shuffle(orders)
        start=len(rows)
        for i,c in enumerate(gen):
            ties=choices[i%len(choices)]
            g=ties[(i//len(choices))%len(ties)]
            pid=f"{fid}-fresh-{i:03d}"
            rows.extend(_quad(fid,fam,designs,c,orders[i],pid,g,encode))
        part=rows[start:]
        flags=("both_on_path","u_displaced","same_operation","same_arity","same_length","xy_equal_length")
        audit["by_family"][fid]=dict(
            excluded_constant_tuples=len(banned),prompts=len(part),
            positions=sorted({r["pos"] for r in part}),
            **{k:sum(r["match"][k] for r in part) for k in flags},
            same_role_count_by_mirror=[sum(r["match"]["same_role_count"][m] for r in part) for m in (0,1)])
    if not rows:
        raise ValueError("No eligible family for targeted and placebo blocking")
    if len({r["id"] for r in rows})!=len(rows) or len({r["prompt"] for r in rows})!=len(rows):
        raise ValueError("Duplicate id or prompt")
    audit.update(families=len(audit["by_family"]),parents=len(rows)//4,prompts=len(rows))
    return dict(rows=rows,sha256=vt.digest(rows),audit=audit)


def build(v1, tokenizer, per_family=16):
    """Use probes.load(data[, block]), or just the released eval_plan.json."""
    if not isinstance(per_family,int) or per_family<1:
        raise ValueError("Expected positive number of parents per family")
    families=v1["families"]
    raw=(json.dumps(dict(families=families),indent=1,sort_keys=True)+"\n").encode()
    if hashlib.sha256(raw).hexdigest()!=probes.FILES["eval_plan.json"]:
        raise ValueError("Expected frozen VarTrace v1 eval_plan")
    if any(k in v1 for k in ("train","M","G1","G2","CF","S","dev_monitor")):
        banned={fid:_banned(fid,f["template"]) for fid,f in families.items()}
        for key in ("train","M","G1","G2","CF","S","dev_monitor"):
            items=v1.get(key,[])
            for row in items.values() if isinstance(items,dict) else items:
                fid=row["family_id"]
                fam=families[fid]
                c=probes.consts_of(fam,row,probes.source_names(fam,row))
                if _key(c) not in banned[fid]:
                    raise ValueError("Unrecognized original parent "+row["id"])

    def encode(text):
        tokens=tokenizer.encode(text,add_special_tokens=False)
        return getattr(tokens,"ids",tokens)

    return _assemble(families,encode,per_family)
