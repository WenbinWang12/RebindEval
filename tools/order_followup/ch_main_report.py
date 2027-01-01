"""Pre-specified reading of part K: equal displacement on the main design of the paper.

    python -m tools.order_followup.ch_main_report --root DIR_OR_TAR --out DIR

See FOLLOWUP_20270101_K.md. The root is the one that ch_main wrote: plan.json, tasks/<task>/match.json and
runs/<key>/{done.json,read.json,read_<state>.json.gz}. A base is read only when every one of its tasks has
ended, and the four bases are read together only when all four are. Until then the report prints which
tasks are missing and no accuracy.

A matched cell is read from the one run that its search accepted. The report recomputes every peak rate
of every search from the displacements on record and stops when one differs from the registered rule.
CPU only, NumPy only.
"""
import argparse
from pathlib import Path

import numpy as np

from . import ch_followup as fu, ch_main_rule as rule

VERSION = "ch-main-v1"
DRAWS, SEED = 20_000, 20270101
MEASURES = ("Train", "Seen", "Rebind", "Rebind_minus_Seen")
PANELS = {"Train": ("M", 256), "Seen": ("G1", 256), "Rebind": ("G2", 768)}
CELLS = ("adamw_ref", "muon_ref", "muon_at_adamw", "p1_at_adamw", "adamw_at_muon")
TASK = ("base", "block", "cell", "arm")
# A contrast needs accepted runs in this many of the four blocks.
LEAST = 3
# A matched cell whose Seen differs from that of its reference by more than this is flagged.
FIT_GAP = 5.0
# A star marks a cell trained to the displacement of the other optimizer. All are deficits when negative.
NATIVE, NEAR, AWAY = "native: muon - adamw", "near: muon* - adamw", "distance: adamw* - adamw"
FLAT, REST = "flattening: muon* - p1*", "rest: p1* - adamw"
FAR, STEP = "far: muon - adamw*", "distance: muon - muon*"
CONTRASTS = {NATIVE: ("muon_ref", "adamw_ref"), NEAR: ("muon_at_adamw", "adamw_ref"), AWAY: ("adamw_at_muon", "adamw_ref"),
             FLAT: ("muon_at_adamw", "p1_at_adamw"), REST: ("p1_at_adamw", "adamw_ref"),
             FAR: ("muon_ref", "adamw_at_muon"), STEP: ("muon_ref", "muon_at_adamw")}
# All three are predicted negative.
PREDICTED = {"K1": NEAR, "K2": AWAY, "K3": FLAT}
# Each split adds up to the native gap on the same blocks.
SPLITS = {"through Muon": (STEP, FLAT, REST), "through AdamW": (AWAY, FAR)}
ONLY = "supported on Rebind, but Seen falls as much"
FIT_WORDS = ("holds at equal fit", "same direction at equal fit, interval includes zero", "does not hold at equal fit")
UNREAD = "not readable"
# Rebind gap of the main table, shown next to the native gap of these runs.
PUBLISHED = {"300m-adamw": -8.7, "1.2b-adamw": -12.9, "300m-muon": -14.1, "1.2b-muon": -32.6}


def table_of(panels, signature):
    """Valid derivations in percent as [family, measure], and the signature of the scored items."""
    if {p: len(panels[p]) for p, _ in PANELS.values()} != dict(PANELS.values()):
        raise ValueError("Incomplete readout")
    items = [(p, r["id"], r["family_id"], r["gold_answer"]) for p, _ in PANELS.values() for r in panels[p]]
    if len(set(items)) != len(items) or (signature is not None and items != signature):
        raise ValueError("Runs were scored on different items")
    families = sorted({x[2] for x in items})
    counts = {}
    for measure, (panel, n) in PANELS.items():
        for f in families:
            got = [r["valid"] for r in panels[panel] if r["family_id"] == f]
            if len(got) != n // 16:
                raise ValueError("Unbalanced families")
            counts[measure, f] = (sum(got), len(got))
    if len(families) != 16:
        raise ValueError("Expected 16 families")
    x = np.array([[100 * counts[m, f][0] / counts[m, f][1] for m in PANELS] for f in families])
    return np.column_stack([x, x[:, 2] - x[:, 1]]), counts, items


def read_run(store, plan, key, exp, signature):
    """One finished and read run: its tables at step 682 and at the fit level, checked against its record."""
    d, digest = f"runs/{key}/", fu.digest(plan)
    done, read = store.load(d + "done.json"), store.load(d + "read.json")
    meta, r = done["meta"], done["result"]
    if meta["plan"] != digest or meta["key"] != key or meta["experiment"] != exp or read["plan"] != digest:
        raise ValueError("Receipt of another plan: " + key)
    log = r["metrics"]
    if [x["step"] for x in log] != list(range(1, plan["steps"] + 1)):
        raise ValueError("Incomplete training log: " + key)
    for i, x in enumerate(log):
        if (x["arm"] != exp["arm"] or x["lr"] != exp["lr"] * plan["factor"][i]
                or x["aux_lr"] != plan["aux_lr"] * plan["factor"][i]):
            raise ValueError(f"Policy or rate differs from the plan at update {i + 1} of {key}")
    curve = [[x["step"], x["monitor"], x["displacement"]] for x in log if "monitor" in x]
    under = [j for j, x in enumerate(curve) if x[1] <= plan["fit"]]
    crossing = None if not under else [curve[under[0] - 1][0] if under[0] else None, curve[under[0]][0]]
    if ([x[0] for x in curve] != plan["nodes"] or curve != r["curve"] or crossing != r["crossing"]
            or r["displacement"]["norm"] != curve[-1][2]):
        raise ValueError("The record of a run does not follow from its log: " + key)
    tables, counts = {}, {}
    for state, step in r["states"].items():
        packet = store.load(d + f"read_{state}.json.gz")
        if packet["receipt"] != fu.digest([digest, key, state, step]):
            raise ValueError("Readout of another state: " + key)
        tables[state], counts[state], signature = table_of(packet["panels"], signature)
    at = {x[0]: x for x in curve}
    fit = None
    if crossing:
        after = tables.get("after", tables["final"])
        if crossing[0] is None:
            fit = dict(table=after, displacement=at[crossing[1]][2], step=crossing[1])
        else:
            a, b = at[crossing[0]], at[crossing[1]]
            w = np.log(a[1] / plan["fit"]) / np.log(a[1] / b[1])
            fit = dict(table=(1 - w) * tables["before"] + w * after, displacement=(1 - w) * a[2] + w * b[2],
                       step=(1 - w) * a[0] + w * b[0])
    return dict(final=dict(table=tables["final"], displacement=curve[-1][2], step=plan["steps"]), fit=fit, curve=curve,
                lr=exp["lr"], counts=counts, states=r["states"]), signature


def check_search(store, plan, name):
    """The record of one search, checked against its runs and against the registered rule."""
    task, digest = plan["tasks"][name], fu.digest(plan)
    head = f"{task['base']}-{task['block']}"
    ref = f"{head}-{task['target']}"
    m = store.load(f"tasks/{name}/match.json")
    history = m["history"]
    pairs = [(h["rate"], h["displacement"]) for h in history]
    if (m["plan"] != digest or m["task"] != name or m["reference"] != ref or m["exponent"] != rule.last_exponent(pairs)
            or [h["iteration"] for h in history] != list(range(1, len(history) + 1))):
        raise ValueError("Search record of another plan or task: " + name)
    if not store.has(f"runs/{ref}/done.json"):
        if history or m["accepted"] is not None:
            raise ValueError("A search has runs but its reference has none: " + name)
        return m
    target = store.load(f"runs/{ref}/done.json")["result"]["displacement"]["norm"]
    for h in history:
        done = store.load(f"runs/{name}-i{h['iteration']}/done.json")
        exp = dict({k: task[k] for k in TASK}, lr=h["rate"], iteration=h["iteration"])
        if (done["meta"]["plan"] != digest or done["meta"]["experiment"] != exp
                or done["result"]["displacement"]["norm"] != h["displacement"] or h["ratio"] != h["displacement"] / target):
            raise ValueError("A search record disagrees with its runs: " + name)
    pilot = None
    if task["block"] != plan["pilot"]:
        pilot = store.load(f"tasks/{task['base']}-{plan['pilot']}-{task['cell']}/match.json")
    accepted, follows = rule.replay(task["first"], pilot, target, pairs, plan["tolerance"], plan["max_runs"])
    failed = store.has(f"runs/{name}-i{len(history) + 1}/diverged.json")
    if m["target"] != target or accepted != m["accepted"] or not (follows or failed):
        raise ValueError("The rates of a search do not follow the registered rule: " + name)
    if accepted is not None:
        h = history[accepted - 1]
        if (m["key"], m["rate"], m["displacement"]) != (f"{name}-i{accepted}", h["rate"], h["displacement"]):
            raise ValueError("A search record names another run than the accepted one: " + name)
    return m


def missing(store, plan, base):
    out = []
    for name, e in plan["tasks"].items():
        if e["base"] != base:
            continue
        if e["kind"] == "matched":
            ended = store.has(f"tasks/{name}/match.json")
        else:
            ended = store.has(f"runs/{name}/read.json") or store.has(f"runs/{name}/diverged.json")
        if not ended:
            out.append(name)
    return out


def collect(store, plan, base, signature):
    """Every run that is read, every search and every failed training of one complete base."""
    records, searches, failed = {}, {}, []
    for name, e in plan["tasks"].items():
        if e["base"] != base:
            continue
        key, exp = name, None
        if e["kind"] == "matched":
            searches[name] = m = check_search(store, plan, name)
            if m["accepted"] is not None:
                key, exp = m["key"], dict({k: e[k] for k in TASK}, lr=m["rate"], iteration=m["accepted"])
        elif store.has(f"runs/{name}/diverged.json"):
            failed.append(name)
        else:
            exp = dict({k: e[k] for k in TASK}, lr=e["lr"])
        if exp:
            records[e["block"], e["cell"]], signature = read_run(store, plan, key, exp, signature)
    return records, searches, failed, signature


def contrasts(records, blocks, point):
    """Contrast -> (array [block, family, measure], the blocks it has) at ``point``, "final" or "fit"."""
    out = {}
    for name, (a, b) in CONTRASTS.items():
        keep = [x for x in blocks if all((x, c) in records and records[x, c][point] for c in (a, b))]
        if keep:
            out[name] = (np.stack([records[x, a][point]["table"] - records[x, b][point]["table"] for x in keep]), keep)
    return out


def draws(blocks):
    rng = np.random.default_rng(SEED)
    return rng.multinomial(16, np.ones(16) / 16, size=DRAWS) / 16, rng.multinomial(len(blocks), np.ones(len(blocks)) / len(blocks),
                                                                                  size=DRAWS)


def resampled(item, blocks, weights):
    """Bootstrap means [draw, measure] of one contrast of one base. A draw without any of its blocks is not a number."""
    x, keep = item
    families, counts = weights
    w = counts[:, [blocks.index(b) for b in keep]].astype(float)
    total = w.sum(1)
    w = np.divide(w, total[:, None], out=np.full_like(w, np.nan), where=total[:, None] > 0)
    means = (families @ x.transpose(1, 0, 2).reshape(x.shape[1], -1)).reshape(-1, x.shape[0], x.shape[2])
    return (w[:, :, None] * means).sum(1)


def summarize(items, blocks, weights):
    """Mean and 95% interval of every measure: over families and blocks, and over bases as their plain mean.

    Families and blocks are drawn once for all bases, since all share them.
    """
    means = np.mean([x.mean((0, 1)) for x, _ in items], axis=0)
    boot = np.mean([resampled(item, blocks, weights) for item in items], axis=0)
    boot = boot[np.isfinite(boot).all(1)]
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    return {m: dict(mean=float(means[i]), lo95=float(lo[i]), hi95=float(hi[i])) for i, m in enumerate(MEASURES)}


def measure_all(per_base, blocks, weights):
    """Every contrast that all the given bases can show, on Rebind and the other measures."""
    out = {}
    for name in CONTRASTS:
        items = [d.get(name) for d in per_base]
        if all(x is not None and len(x[1]) >= LEAST for x in items):
            out[name] = dict(summarize(items, blocks, weights), blocks=[x[1] for x in items])
    return out


def supported(got, name):
    """Rebind falls, with its interval below zero, and it falls by more than Seen."""
    r = got.get(name)
    return r is not None and r["Rebind"]["hi95"] < 0 and r["Rebind_minus_Seen"]["mean"] < 0


def word(got, name):
    r = got.get(name)
    if r is None:
        return UNREAD
    w = fu.verdict(r["Rebind"]["mean"], r["Rebind"]["lo95"], r["Rebind"]["hi95"], -1)
    return ONLY if w == fu.VERDICTS[0] and not supported(got, name) else w


def reading(got):
    """The registered word for what the native gap is made of."""
    if any(got.get(n) is None for n in (NATIVE, NEAR, AWAY, FLAT)):
        return UNREAD
    if not supported(got, NATIVE):
        return "no native gap to explain"
    near, away, flat = (supported(got, n) for n in (NEAR, AWAY, FLAT))
    if not near:
        return "distance" if away else "not separated"
    if flat:
        return "distance and flattening" if away else "flattening"
    return "distance and another property of Muon" if away else "another property of Muon"


def at_fit(got, name):
    r = got.get(name)
    if r is None:
        return UNREAD
    return FIT_WORDS[0] if r["Rebind"]["hi95"] < 0 else FIT_WORDS[1] if r["Rebind"]["mean"] < 0 else FIT_WORDS[2]


def splits(per_base, blocks, weights):
    """The native Rebind gap as sums of trained differences, on the blocks that hold all five cells."""
    common = []
    for d in per_base:
        if any(n not in d for n in CONTRASTS):
            return None
        keep = [b for b in blocks if all(b in d[n][1] for n in CONTRASTS)]
        if len(keep) < LEAST:
            return None
        common.append({n: (d[n][0][[d[n][1].index(b) for b in keep]], keep) for n in CONTRASTS})
    value = {n: summarize([c[n] for c in common], blocks, weights)["Rebind"] for n in CONTRASTS}
    total = value[NATIVE]["mean"]
    for name, parts in SPLITS.items():
        if not np.isclose(sum(value[p]["mean"] for p in parts), total):
            raise ValueError("A split does not add up: " + name)
    return dict(native=value[NATIVE], blocks=[c[NATIVE][1] for c in common],
                **{name: {p: dict(value[p], share=value[p]["mean"] / total if total else None) for p in parts}
                   for name, parts in SPLITS.items()})


def block_of(per_final, per_fit, blocks, weights):
    final, fit = measure_all(per_final, blocks, weights), measure_all(per_fit, blocks, weights)
    return dict(reading=reading(final), predictions={k: dict(contrast=n, word=word(final, n), fit=at_fit(fit, n))
                                                     for k, n in PREDICTED.items()},
                gap_without_flattening=word(final, REST), contrasts=final, contrasts_at_equal_fit=fit,
                splits=splits(per_final, blocks, weights))


def show(label, block):
    print(f"{label} -> {block['reading']}")
    for k, p in block["predictions"].items():
        print(f"   {k} {p['contrast']:26s} {p['word']}; {p['fit']}")
    for title, got in (("step 682", block["contrasts"]), ("training loss 0.01", block["contrasts_at_equal_fit"])):
        for name, r in got.items():
            print(f"   {title:18s} {name:26s}", "  ".join(f"{m} {r[m]['mean']:+.2f} [{r[m]['lo95']:+.2f}, {r[m]['hi95']:+.2f}]"
                                                          for m in ("Rebind", "Seen", "Rebind_minus_Seen")))
    if block["splits"]:
        for name in SPLITS:
            print(f"   split {name}:", "; ".join(f"{p} {v['mean']:+.2f} ({100 * v['share']:.0f}%)"
                                                 for p, v in block["splits"][name].items()),
                  f"= {block['splits']['native']['mean']:+.2f}")


def write_base(out, base, records, searches):
    rows, fam, curves = [], [], []
    for (b, c), r in sorted(records.items(), key=lambda x: (x[0][0], CELLS.index(x[0][1]))):
        for point in ("final", "fit"):
            if r[point]:
                rows.append([base, b, c, r["lr"], point, r[point]["step"], r[point]["displacement"],
                             *r[point]["table"].mean(0).tolist()])
        for state, counts in r["counts"].items():
            fam += [[base, b, c, state, r["states"][state], m, f, *v] for (m, f), v in counts.items()]
        curves += [[base, b, c, *x] for x in r["curve"]]
    fu.write_csv(out / base / "runs.csv", ["base", "block", "cell", "peak_rate", "point", "step", "displacement", *MEASURES], rows)
    fu.write_csv(out / base / "families.csv", ["base", "block", "cell", "state", "step", "measure", "family", "valid", "items"], fam)
    fu.write_csv(out / base / "curves.csv", ["base", "block", "cell", "step", "train_probe_loss", "displacement"], curves)
    rows = [[n, h["iteration"], h["rate"], h["displacement"], m["target"], h["ratio"], int(h["iteration"] == m["accepted"]), m["reason"]]
            for n, m in sorted(searches.items()) for h in m["history"]]
    fu.write_csv(out / base / "matching.csv", ["task", "run", "peak_rate", "displacement", "target", "ratio", "accepted",
                                               "end_of_search"], rows)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    store = fu.Store(args.root)
    plan = store.load("plan.json")
    if plan["experiment"] != VERSION:
        raise ValueError("Not a root of part K")
    blocks, signature = list(plan["blocks"]), None
    weights = draws(blocks)
    result, finals, fits = dict(plan=fu.digest(plan), bases={}), {}, {}
    for base in plan["bases"]:
        left = missing(store, plan, base)
        if left:
            result["bases"][base] = dict(complete=False, missing=left)
            print(base, "NOT COMPLETE, not read.", len(left), "tasks missing:", *left)
            continue
        records, searches, failed, signature = collect(store, plan, base, signature)
        write_base(args.out, base, records, searches)
        finals[base], fits[base] = (contrasts(records, blocks, point) for point in ("final", "fit"))
        cells = {c: {point: dict(blocks=len(got), displacement=float(np.mean([r["displacement"] for r in got])),
                                 **dict(zip(MEASURES, np.mean([r["table"].mean(0) for r in got], axis=0).tolist())))
                     for point in ("final", "fit") if (got := [r[point] for (_, k), r in records.items() if k == c and r[point]])}
                 for c in CELLS}
        lost = {n: m["reason"] for n, m in searches.items() if m["accepted"] is None}
        block = block_of([finals[base]], [fits[base]], blocks, weights)
        fit_gap = {name: block["contrasts"][name]["Seen"]["mean"] for name in (NEAR, AWAY, REST)
                   if name in block["contrasts"] and abs(block["contrasts"][name]["Seen"]["mean"]) > FIT_GAP}
        result["bases"][base] = dict(block, complete=True, failed=failed, not_matched=lost, cells=cells, fit_differs=fit_gap,
                                     published_gap=PUBLISHED[base],
                                     level_not_reached=[f"{b}-{c}" for (b, c), r in records.items() if not r["fit"]])
        print()
        print(base, "failed", failed, "not matched", lost)
        for c, x in cells.items():
            for point, v in x.items():
                print(f"   {c:14s} {point:5s} blocks {v['blocks']} displacement {v['displacement']:7.2f}",
                      "  ".join(f"{m} {v[m]:.2f}" for m in MEASURES[:3]))
        print("   Rebind gap of the main table", PUBLISHED[base], "; Seen differs by more than", FIT_GAP, "points in", fit_gap or "none")
        show(base, block)
    print()
    if len(finals) == len(plan["bases"]):
        result["together"] = block_of(list(finals.values()), list(fits.values()), blocks, weights)
        show("FOUR BASES TOGETHER (registered)", result["together"])
        rows = []
        groups = {**{b: result["bases"][b] for b in finals}, "together": result["together"]}
        for name, block in groups.items():
            for point, got in (("final", block["contrasts"]), ("fit", block["contrasts_at_equal_fit"])):
                rows += [[name, point, c, m, *(r[m][k] for k in ("mean", "lo95", "hi95")), " | ".join(" ".join(b) for b in r["blocks"])]
                         for c, r in got.items() for m in MEASURES]
        fu.write_csv(args.out / "contrasts.csv", ["group", "point", "contrast", "measure", "mean", "lo95", "hi95", "blocks"], rows)
    else:
        print("The registered reading needs all four bases. Complete:", list(finals) or "none")
    fu.save_json(args.out / "readout.json", result)
    store.close()


if __name__ == "__main__":
    main()
