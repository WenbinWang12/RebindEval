"""VarTrace re-scoring of saved generations (read-only): derivation validity, chance-referenced error classes, and
stale-role errors on G2.

Cells as in vt_analyze.py (selected LR-grid points and every E1-phase cell).  By default only the final evaluation
step is used.  ``--step`` selects a particular registered evaluation step.
For every item the premises are parsed from the prompt and the produced lines from the generation (LINE pattern of
vt_task.check). A produced line is true when it names a problem variable, its last value is that variable's value, and,
when it carries a symbolic right-hand side, that side equals the premise and the substituted operand values (if written)
are the operands' values. Item classes: exact (vt_task solution_correct), valid (answer correct and every produced line
true; omitted steps allowed), answer_only (answer correct, some produced line false), wrong (answer incorrect).

First false line of a non-valid item (generation order), or the answer when every line is true:
  unknown_name   the line defines a name that is not a problem variable;
  definition     wrong symbolic right-hand side, split into
                   stale_role  equal to the current premise of a slot this name occupied in a training name map
                   other_line  equal to the current premise of another slot
                   stale_names equal (constants masked) to the premise of a trained slot of this name written with the
                               training map's names
                   novel       none of these;
  substitution   right definition, an operand value written wrong;
  result         right definition and operands, wrong result;
  answer         every produced line true, answer wrong or missing;
  format         unparsable value.
Chance references: among definition errors that copy another current line (stale_role + other_line), the stale_role
share expected if the copied slot were uniform over the other slots; for substitution and result errors, the rate at
which the wrong number equals another variable's value expected if it were uniform over the 22 wrong residues; among
those collisions, the share equal to the value of a variable now in a slot the name occupied in training (stale value),
against the share of such values among the colliding candidates. Result errors are also split by where the wrong
number appears first: an operand of the same line, earlier in the prompt or solution, or nowhere before.
Muon - AdamW differences of the valid rate use the two-way (families x blocks) bootstrap of vt_analyze.py.
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

LINE = re.compile(r"([a-z]{3}) = ([^.]*?)\.(?=\s|$)")
ANSWER = re.compile(r"Answer:\s*(-?\d+)")
NAME = re.compile(r"[a-z]{3}")


def norm(s):
    return " ".join(s.split())


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def family_maps(vt_task, vt_generate):
    """Replays vt_generate's surface draws: per family the template and the name maps by name_mapping_index."""
    pool, out = vt_task.name_pool(), {}
    for f in range(16):
        tpl = vt_task.make_template(f)
        n = len(tpl["slots"])
        rng = vt_task.rng_for("surfaces", f)
        train = [rng.sample(pool, n) for _ in range(vt_generate.TRAIN_MAPS)]
        names = sorted({x for m in train for x in m})
        taken = {tuple(m) for m in train}
        held = []
        for _ in range(vt_generate.SELECT_MAPS + vt_generate.REPORT_MAPS):
            m = vt_generate.heldout_map(train, names, n, rng, taken)
            taken.add(tuple(m))
            held.append(m)
        trained = collections.defaultdict(set)
        for m in train:
            for s, x in enumerate(m):
                trained[x].add(s)
        masked = {}
        for m in train:
            for s, x in enumerate(m):
                rhs = vt_task.premise(tpl, {i: 0 for i in range(n)}, m, s).split(" = ", 1)[1].rstrip(".")
                masked.setdefault(x, set()).add(re.sub(r"\d+", "#", norm(rhs)))
        out[f"vt{f:02d}"] = {"tpl": tpl, "maps": train + held, "trained": trained, "masked": masked}
    return out


def stale_value(name, got, others, m, vals, fam):
    """Whether a wrong number is the value of a variable now sitting in a slot this name occupied in training, and the
    share of the other values with that property (chance reference given a collision)."""
    vt = {vals[m[t]] for t in fam["trained"][name] - {m.index(name)}} - {vals[name]}
    return {"stale_value": got in vt, "p_stale_value": len(others & vt) / len(others) if others else 0.0}


def score(item, gen, fam):
    tpl, m = fam["tpl"], fam["maps"][item["name_mapping_index"]]
    body = item["prompt"].split("\n")[1:]
    prem = {}
    for ln in body:
        if ln.startswith("Question:"):
            break
        name, rhs = ln.split(" = ", 1)
        prem[name] = norm(rhs.rstrip("."))
    vals = item["all_values"]
    a = ANSWER.search(gen)
    answer = int(a.group(1)) if a else None
    sol = gen[:a.start()] if a else gen
    first = None
    for name, rhs in LINE.findall(sol):
        parts = [norm(p) for p in rhs.split("=")]
        if name not in prem:
            first = {"cls": "unknown_name"}
            break
        try:
            v = int(parts[-1])
        except ValueError:
            first = {"cls": "format"}
            break
        if len(parts) >= 2 and not re.fullmatch(r"-?\d+", prem[name]):
            sym = parts[0]
            if sym != prem[name]:
                s_now = m.index(name)
                hit = [y for y in prem if y != name and prem[y] == sym]
                stale = [y for y in hit if m.index(y) in fam["trained"][name]]
                if stale:
                    cls = "stale_role"
                elif hit:
                    cls = "other_line"
                elif re.sub(r"\d+", "#", sym) in fam["masked"].get(name, ()):
                    cls = "stale_names"
                else:
                    cls = "novel"
                n = len(m)
                first = {"cls": "definition", "sub": cls,
                         "p_stale": len(fam["trained"][name] - {s_now}) / (n - 1)}
                break
            if len(parts) >= 3:
                want = NAME.sub(lambda t: str(vals[t.group(0)]), sym)
                got = parts[1]
                if norm(got) != norm(want):
                    ops, gv = NAME.findall(sym), re.findall(r"-?\d+", got)
                    wrong = [(o, int(x)) for o, x in zip(ops, gv) if int(x) != vals[o]]
                    if wrong:
                        o, x = wrong[0]
                        others = {vals[y] for y in vals if y != o} - {vals[o]}
                        first = {"cls": "substitution", "collision": x in others, "p_coll": len(others) / 22,
                                 **stale_value(o, x, others, m, vals, fam)}
                    else:
                        first = {"cls": "format"}
                    break
        if v != vals[name]:
            others = {vals[y] for y in vals if y != name} - {vals[name]}
            ops = [vals[o] for o in NAME.findall(parts[0]) if o in vals] if len(parts) >= 2 else []   # names outside the item are no operands
            seen = {int(x) for x in re.findall(r"\d+", item["prompt"].split("Question:")[0] + sol[:sol.find(rhs)])}
            first = {"cls": "result", "collision": v in others, "p_coll": len(others) / 22,
                     "copy": "operand" if v in ops else "seen" if v in seen else "unseen",
                     **stale_value(name, v, others, m, vals, fam)}
            break
    ans_ok = answer == item["answer"]
    if first is None:
        cat = "valid" if ans_ok else "wrong"
        if not ans_ok:
            first = {"cls": "answer"}
    else:
        cat = "answer_only" if ans_ok else "wrong"
    return cat, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts", type=Path, required=True, help="rr_vartrace_v1_20261024 scripts (vt_task, vt_generate)")
    ap.add_argument("--data", type=Path, required=True, help="rr_vartrace_v1_E1 data directory")
    ap.add_argument("--lr-campaign", type=Path, action="append", required=True)
    ap.add_argument("--e1-campaign", type=Path, required=True)
    ap.add_argument("--decision", type=Path, required=True)
    ap.add_argument("--root-map", nargs=2, metavar=("OLD", "NEW"), help="rewrite the campaigns' eval_root prefix")
    ap.add_argument("--step", type=int,
                    help="score this registered evaluation step (default: each cell's final step)")
    ap.add_argument("--extended-output", action="store_true",
                    help="include budget/step and exact/valid/answer unit columns even for a 682-step run")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.scripts))
    import vt_task
    import vt_generate
    fams = family_maps(vt_task, vt_generate)
    items = {}
    for probe in ("M", "G1", "G2", "CF"):
        for r in rows(a.data / f"probe_{probe}.jsonl"):
            items[r["id"]] = r
    bad = 0
    for r in items.values():
        f = fams[r["family_id"]]
        m = f["maps"][r["name_mapping_index"]]
        cl = vt_task.closure(f["tpl"])
        if set(m) != set(r["all_values"]) or [g[0] for g in r["gold_lines"]] != [m[i] for i in cl]:
            bad += 1
    if bad:
        raise SystemExit(f"name-map replay disagrees with {bad} items")
    best = {v["best_cell"] for v in json.loads(a.decision.read_text())["decision"].values()}
    cells = []
    for p in a.lr_campaign + [a.e1_campaign]:
        camp = json.loads(p.read_text())
        root = camp["eval_root"]
        if a.root_map and root.startswith(a.root_map[0]):
            root = a.root_map[1] + root[len(a.root_map[0]):]
        cells += [(c, root) for c in camp["cells"] if camp["phase"] == "E1" or c["id"] in best]
    # The historical 1x campaign has a 682-step horizon.  Keep its explicit final-step
    # invocation byte-compatible as well as the original no-argument invocation.  Every
    # other selected step uses the extended budget/step schema below.
    legacy_units = (not a.extended_output and (a.step is None or
                    (a.step == 682 and cells and all(c["steps"] == 682 for c, _ in cells)))
                    )
    cats = collections.defaultdict(collections.Counter)      # (src, opt, probe, level) -> class counts
    errs = collections.defaultdict(collections.Counter)      # (src, opt, probe, level) -> first-error counts
    stale = collections.defaultdict(lambda: [0, 0, 0.0])     # copies, stale, expected stale
    coll = collections.defaultdict(lambda: [0, 0, 0.0])      # value errors, collisions, expected collisions
    sval = collections.defaultdict(lambda: [0, 0, 0.0])      # collisions, stale-value hits, expected stale-value hits
    rcopy = collections.defaultdict(collections.Counter)     # result errors by source of the wrong number
    unit_valid = collections.defaultdict(list)               # ... -> valid flags
    unit_scores = collections.defaultdict(list)              # ... -> (exact, valid, answer) flags
    for c, root in cells:
        block = f"k{c['rotation']}-o{c['order_seed'] % 100}"
        final_step = max(c["eval_steps"])
        step = final_step if a.step is None else a.step
        if step not in c["eval_steps"]:
            raise SystemExit(f"requested evaluation step {step} is not registered for {c['id']}: {c['eval_steps']}")
        d = Path(root) / c["id"] / f"step{step:04d}"
        if not (d / "COMPLETE.json").exists():
            raise SystemExit(f"incomplete evaluation: {d}")
        for probe in ("M", "G1", "G2", "CF"):
            for g in rows(d / f"{probe}.jsonl"):
                item = items[g["id"]]
                cat, first = score(item, g["generated_text"], fams[item["family_id"]])
                if g["solution_correct"] and cat != "valid":
                    raise SystemExit(f"exact solution scored {cat}: {c['id']} {g['id']}")
                if g["answer_correct"] != (cat in ("valid", "answer_only")):
                    raise SystemExit(f"answer disagreement: {c['id']} {g['id']}")
                k = (c["source"], c["optimizer"], probe, g["level"])
                cats[k][cat] += 1
                cats[k]["exact"] += bool(g["solution_correct"])
                cats[k]["n"] += 1
                unit_key = k + (block, g["probe_unit"], g["family_id"])
                unit_valid[unit_key].append(cat == "valid")
                unit_scores[unit_key].append((bool(g["solution_correct"]), cat == "valid",
                                              bool(g["answer_correct"])))
                if first:
                    cls = first["cls"] + ("/" + first["sub"] if "sub" in first else "")
                    errs[k][cls] += 1
                    if first.get("sub") in ("stale_role", "other_line"):
                        s = stale[k]
                        s[0] += 1
                        s[1] += first["sub"] == "stale_role"
                        s[2] += first["p_stale"]
                    if "copy" in first:
                        rcopy[k][first["copy"]] += 1
                    if "collision" in first:
                        s = coll[k]
                        s[0] += 1
                        s[1] += first["collision"]
                        s[2] += first["p_coll"]
                        if first["collision"]:
                            s = sval[k]
                            s[0] += 1
                            s[1] += first["stale_value"]
                            s[2] += first["p_stale_value"]
    rng = np.random.default_rng(20261025)
    step_label = "final step" if a.step is None else f"step {a.step}"
    lines = [f"# VarTrace re-scoring ({a.label}, {step_label})", "",
             "## Item classes (%): exact solution, valid derivation (steps may be omitted), answer correct with a false "
             "line, wrong answer", "",
             "| source | probe | level | optimizer | n | exact | valid | answer_only | wrong |", "|---|---|---|---|---|---|---|---|---|"]
    res = {"classes": {}, "errors": {}, "stale": {}, "collision": {}, "valid_diff": {}}
    for k in sorted(cats):
        c = cats[k]
        pct = {x: 100 * c[x] / c["n"] for x in ("exact", "valid", "answer_only", "wrong")}
        res["classes"]["/".join(map(str, k))] = dict(n=c["n"], **pct)
        lines.append(f"| {k[0]} | {k[2]} | L{k[3]} | {k[1]} | {c['n']} | " + " | ".join(f"{pct[x]:.1f}" for x in pct) + " |")
    lines += ["", "## Valid-derivation rate: Muon - AdamW (pp, two-way bootstrap 95% CI)", "",
              "| source | probe | level | AdamW | Muon | Muon - AdamW |", "|---|---|---|---|---|---|"]
    for s in ("A", "M"):
        for probe in ("M", "G1", "G2", "CF"):
            for lv in range(4):
                cell = collections.defaultdict(list)
                for key, v in unit_valid.items():
                    if key[:4] == (s, "adamw", probe, lv):
                        other = (s, "muon") + key[2:]
                        if other in unit_valid:
                            cell[key[6], key[4]].append(100 * (np.mean(unit_valid[other]) - np.mean(v)))
                if not cell:
                    continue
                fl, bl = sorted({f for f, _ in cell}), sorted({b for _, b in cell})
                diff = float(np.mean([d for v in cell.values() for d in v]))
                draws = []
                for _ in range(2000):
                    fi, bi = rng.choice(len(fl), len(fl)), rng.choice(len(bl), len(bl))
                    vals = [d for x in fi for y in bi for d in cell.get((fl[x], bl[y]), [])]
                    if vals:
                        draws.append(np.mean(vals))
                lo, hi = np.percentile(draws, [2.5, 97.5])
                va, vm = (res["classes"][f"{s}/{o}/{probe}/{lv}"]["valid"] for o in ("adamw", "muon"))
                res["valid_diff"][f"{s}/{probe}/L{lv}"] = {"diff": diff, "ci95": [float(lo), float(hi)]}
                lines.append(f"| {s} | {probe} | L{lv} | {va:.1f} | {vm:.1f} | {diff:+.1f} [{lo:+.1f}, {hi:+.1f}] |")
    lines += ["", "## G2 first errors (% of G2 items)", ""]
    classes = sorted({x for k in errs if k[2] == "G2" for x in errs[k]})
    lines += ["| source | level | optimizer | " + " | ".join(classes) + " |", "|---|---|---|" + "---|" * len(classes)]
    for k in sorted(errs):
        if k[2] != "G2":
            continue
        n = cats[k]["n"]
        res["errors"]["/".join(map(str, k))] = dict(errs[k])
        lines.append(f"| {k[0]} | L{k[3]} | {k[1]} | " + " | ".join(f"{100 * errs[k][x] / n:.1f}" for x in classes) + " |")
    lines += ["", "## G2 definition errors that copy another current line: stale-role share vs uniform-slot chance", "",
              "| source | level | optimizer | copies | stale_role | observed share | chance share |", "|---|---|---|---|---|---|---|"]
    for k in sorted(stale):
        if k[2] != "G2":
            continue
        n, st, ex = stale[k]
        res["stale"]["/".join(map(str, k))] = {"copies": n, "stale": st, "expected": ex}
        lines.append(f"| {k[0]} | L{k[3]} | {k[1]} | {n} | {st} | {100 * st / n:.1f} | {100 * ex / n:.1f} |")
    lines += ["", "## G2 wrong numbers (substitution and result errors): collision with another variable's value", "",
              "| source | level | optimizer | value errors | collisions | observed rate | chance rate |", "|---|---|---|---|---|---|---|"]
    for k in sorted(coll):
        if k[2] != "G2":
            continue
        n, co, ex = coll[k]
        res["collision"]["/".join(map(str, k))] = {"errors": n, "collisions": co, "expected": ex}
        lines.append(f"| {k[0]} | L{k[3]} | {k[1]} | {n} | {co} | {100 * co / n:.1f} | {100 * ex / n:.1f} |")
    lines += ["", "## G2 colliding wrong numbers: value of the variable now in a trained slot of the name, vs chance", "",
              "| source | level | optimizer | collisions | stale_value | observed share | chance share |",
              "|---|---|---|---|---|---|---|"]
    res["stale_value"] = {}
    for k in sorted(sval):
        if k[2] != "G2":
            continue
        n, st, ex = sval[k]
        res["stale_value"]["/".join(map(str, k))] = {"collisions": n, "stale": st, "expected": ex}
        lines.append(f"| {k[0]} | L{k[3]} | {k[1]} | {n} | {st} | {100 * st / n:.1f} | {100 * ex / n:.1f} |")
    lines += ["", "## G2 result errors (right definition and operands, wrong result): where the wrong number comes from (%)",
              "", "| source | level | optimizer | result errors | an operand of the line | earlier in prompt or solution | "
              "not seen before |", "|---|---|---|---|---|---|---|"]
    res["result_copy"] = {}
    for k in sorted(rcopy):
        if k[2] != "G2":
            continue
        c, n = rcopy[k], sum(rcopy[k].values())
        res["result_copy"]["/".join(map(str, k))] = dict(c)
        lines.append(f"| {k[0]} | L{k[3]} | {k[1]} | {n} | " + " | ".join(f"{100 * c[x] / n:.1f}" for x in
                                                                     ("operand", "seen", "unseen")) + " |")
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "VT_RESCORE_UNITS.csv").open("w") as f:    # long format for probe_interaction.py (acc = valid rate)
        # Keep the historical no-argument output byte-identical.  Explicit-step runs carry
        # the run budget and absolute evaluation step needed to combine multiple passes.
        if legacy_units:
            f.write("cell,source,optimizer,rotation,seed,step,probe,unit,family,level,acc\n")
        else:
            f.write("cell,source,optimizer,rotation,seed,budget,step,probe,unit,family,level,exact_acc,valid_acc,answer_acc\n")
        for (s, o, probe, lv, block, unit, fam), v in sorted(unit_valid.items()):
            rot, seed = block[1:].split("-o")
            if legacy_units:
                f.write(f"{s}-{o}-{block},{s},{o},{rot},{seed},0,{probe},{unit},{fam},{lv},{np.mean(v)}\n")
            else:
                # All cells in one invocation have a single selected step, while their
                # declared horizon may differ in a multi-pass campaign.
                budget = next(c["steps"] for c, _ in cells
                              if c["source"] == s and c["optimizer"] == o
                              and f"k{c['rotation']}-o{c['order_seed'] % 100}" == block)
                scores = np.asarray(unit_scores[(s, o, probe, lv, block, unit, fam)], dtype=float)
                f.write(f"{s}-{o}-{block},{s},{o},{rot},{seed},{budget},{a.step},{probe},{unit},{fam},{lv},"
                        f"{scores[:,0].mean()},{scores[:,1].mean()},{scores[:,2].mean()}\n")
    (a.out / "VT_RESCORE.json").write_text(json.dumps(res, indent=1) + "\n")
    (a.out / "VT_RESCORE.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
