"""Pre-specified reading of the runs that were trained to the displacement of the other optimizer.

    python -m tools.order_followup.ch_equal_report --root 300m=DIR_OR_TAR [--root 130m=DIR_OR_TAR]
        [--root 520m=DIR_OR_TAR] [--root 1.2b=DIR_OR_TAR] --out DIR

Part J of FOLLOWUP_20261231_J.md. A root is that of one width as ch_equal wrote it: plan.json,
tasks/<task>/match.json and runs/<key>/{done.json,step_<n>.json.gz}. Every width is read on its own.
130M, 520M and 1.2B are also read together, as the mean of their contrasts.

A matched cell is read from the one run that its search accepted. The report checks that this run
lies within the registered tolerance of its target, and recomputes every peak rate of every search
from the displacements on record: a rate that the registered rule does not give stops the report.
A unit without an accepted run is left out of the contrasts of its cell and listed.

The contrasts are read at step 682 on Rebind. Neutral C and the class of part E are shown next to
it. CPU only, NumPy only.
"""
import argparse
from pathlib import Path

import numpy as np

from . import ch_equal_rule as rule, ch_followup as fu, ch_forms as forms, ch_forms_report as fr, ch_rates_report as rr
from . import ch_spectral_report as pr

ALL = fr.ALL
VERSION = "ch-equal-v1"
SIZES = ("130m", "300m", "520m", "1.2b")
# The widths that no earlier reading of displacement has seen. Only they are read together.
NEW = ("130m", "520m", "1.2b")
# The sign is the direction in which a deficit moves the measure.
MEASURES = rr.MEASURES
SHOWN = ("Seen", "Rebind", "Rebind_minus_Seen", "neutral_C", forms.PRIMARY)
SEEN_FLOOR = 80.0
EXP = ("rotation", "seed", "mirror", "block", "cell", "arm")
CELLS = ("adamw_ref", "muon_ref", "muon_at_adamw", "p1_at_adamw", "p05_at_adamw", "p025_at_adamw", "adamw_at_muon",
         "adamw_lr2e-4", "adamw_lr3e-4")
LADDER = ("adamw_ref", "adamw_lr2e-4", "adamw_lr3e-4")
# A star marks a cell that was trained to the displacement of the cell after "at".
NEAR, NEAR_P1, SHAPE = "near: muon* - adamw", "near: p1* - adamw", "near: p1* - muon*"
FAR, AWAY, AWAY_MUON = "far: muon - adamw*", "distance: adamw* - adamw", "distance: muon - muon*"
NATIVE, SLOPE = "native: muon - adamw", "slope: adamw on log displacement"
CONTRASTS = {
    NEAR: ("muon_at_adamw", "adamw_ref"), NEAR_P1: ("p1_at_adamw", "adamw_ref"),
    "near: p05* - adamw": ("p05_at_adamw", "adamw_ref"), "near: p025* - adamw": ("p025_at_adamw", "adamw_ref"),
    SHAPE: ("p1_at_adamw", "muon_at_adamw"),
    "near: p05* - muon*": ("p05_at_adamw", "muon_at_adamw"), "near: p025* - muon*": ("p025_at_adamw", "muon_at_adamw"),
    FAR: ("muon_ref", "adamw_at_muon"), AWAY: ("adamw_at_muon", "adamw_ref"), AWAY_MUON: ("muon_ref", "muon_at_adamw"),
    NATIVE: ("muon_ref", "adamw_ref"),
    "ladder: adamw@2e-4 - adamw": ("adamw_lr2e-4", "adamw_ref"), "ladder: adamw@3e-4 - adamw": ("adamw_lr3e-4", "adamw_ref"),
}
# Name, contrast, predicted sign on Rebind. Fixed from the readings of parts C and F, which interpolated.
PREDICTED = (("J1", NEAR, -1), ("J2", AWAY, -1), ("J3", NEAR_P1, -1), ("J4", AWAY_MUON, -1), ("J5", SLOPE, -1))
PRIMARY = ("J1", "J2")
# Read without a predicted sign.
OPEN = (FAR, SHAPE, "near: p05* - muon*", "near: p025* - muon*", NATIVE)
GAPS = ("deficit at both distances", "deficit at AdamW's distance only", "deficit at Muon's distance only",
        "no deficit shown at equal displacement")
DISTANCES = ("both optimizers lose with distance", "AdamW only", "Muon only", "not shown")
FLAT = ("flattening costs", "flattening helps", "no effect of flattening shown")
UNREAD = "not readable"


def read_run(store, plan, key, exp, reference):
    """Verified readouts of one finished run: {step: (family table, training loss, displacement)}."""
    d, digest, nodes = f"runs/{key}/", fu.digest(plan), plan["nodes"]
    done = store.load(d + "done.json")
    meta = done["meta"]
    if meta["experiment"] != exp or meta["key"] != key or meta["plan"] != digest:
        raise ValueError("Receipt of another plan: " + key)
    identity = fu.digest([digest, key, False])
    last, out = store.load(d + f"step_{nodes[-1]}.json.gz")["metrics"], {}
    for node in nodes:
        label = f"step_{node}"
        packet = store.load(d + label + ".json.gz")
        fu.check_packet(packet, identity, label, node)
        log, summary = packet["metrics"], done["result"][label]
        if (log != last[:node] or packet["monitor"] != summary["monitor"]
                or packet["displacement"]["norm"] != summary["displacement"]["norm"]):
            raise ValueError("Readout is not on the final trajectory " + key + " " + label)
        for i, row in enumerate(log):
            if (row["arm"] != exp["arm"] or row["lr"] != exp["lr"] * plan["factor"][i]
                    or row["aux_lr"] != plan["aux_lr"] * plan["factor"][i]):
                raise ValueError(f"Policy or rate differs from the plan at update {i + 1} of {key}")
        rows = packet["grid"]["rows"]
        if len(rows) != 2048 or any(x["h"] != 2 * exp["mirror"] - 1 for x in rows):
            raise ValueError("Grid of the other mirror " + key)
        table, reference = fu.family_table(packet, reference)
        out[node] = (table, packet["monitor"], packet["displacement"]["norm"])
    return out, reference


def check_search(store, plan, name, records):
    """The record of one search, checked against its runs and against the registered rule."""
    task, digest, last = plan["tasks"][name], fu.digest(plan), f"step_{plan['nodes'][-1]}"
    unit = f"k{task['rotation']}-s{task['seed']}-m{task['mirror']}"
    ref = f"{unit}-{task['target']}"
    m = store.load(f"tasks/{name}/match.json")
    history = m["history"]
    pairs = [(h["rate"], h["displacement"]) for h in history]
    if (m["plan"] != digest or m["task"] != name or m["cell"] != task["cell"] or m["reference"] != ref
            or [h["iteration"] for h in history] != list(range(1, len(history) + 1))
            or m["exponent"] != rule.last_exponent(pairs)):
        raise ValueError("Search record of another plan or task: " + name)
    out = dict(task=name, cell=task["cell"], unit=unit, accepted=None, reason=m["reason"], history=history, target=m["target"])
    if ref not in records:
        if history or m["accepted"] is not None:
            raise ValueError("A search has runs but its reference has no reading: " + name)
        return out
    target = records[ref]["nodes"][plan["nodes"][-1]][2]
    for h in history:
        key = f"{name}-i{h['iteration']}"
        done = store.load(f"runs/{key}/done.json")
        e = done["meta"]["experiment"]
        if (done["meta"]["plan"] != digest or e != dict({k: task[k] for k in EXP}, lr=h["rate"], iteration=h["iteration"])
                or done["result"][last]["displacement"]["norm"] != h["displacement"] or h["ratio"] != h["displacement"] / target):
            raise ValueError("A search record disagrees with its runs: " + key)
    pilot = None
    if unit != plan["pilot"]:
        pilot = store.load(f"tasks/{plan['pilot']}-{task['cell']}/match.json")
    accepted, follows = rule.replay(task["first"], pilot, target, pairs, plan["tolerance"], plan["max_runs"])
    if m["target"] != target or not follows or accepted != m["accepted"]:
        raise ValueError("The rates of a search do not follow the registered rule: " + name)
    if accepted is not None:
        h = history[accepted - 1]
        if (m["key"], m["rate"], m["displacement"], m["ratio"]) != (f"{name}-i{accepted}", h["rate"], h["displacement"],
                                                                    h["ratio"]):
            raise ValueError("A search record names another run than the accepted one: " + name)
        out.update(accepted=accepted, key=m["key"], rate=h["rate"], displacement=h["displacement"], ratio=h["ratio"])
    return out


def collect(store):
    """Verified readouts of every run that is read, the tasks that are not finished or failed, and every search."""
    plan = store.load("plan.json")
    if plan.get("experiment") != VERSION:
        raise ValueError("Not a root of part J")
    last = plan["nodes"][-1]
    records, pending, failed, searches, reference = {}, [], [], {}, None
    with fr.extended():
        for name, task in plan["tasks"].items():
            if task["kind"] == "matched":
                continue
            if store.has(f"runs/{name}/diverged.json"):
                failed.append(name)
            elif not store.has(f"runs/{name}/done.json"):
                pending.append(name)
            else:
                nodes, reference = read_run(store, plan, name, {k: task[k] for k in (*EXP, "lr")}, reference)
                records[name] = dict(task=task, lr=task["lr"], nodes=nodes, ratio=None)
        for name, task in plan["tasks"].items():
            if task["kind"] != "matched":
                continue
            if not store.has(f"tasks/{name}/match.json"):
                pending.append(name)
                continue
            searches[name] = s = check_search(store, plan, name, records)
            if s["accepted"] is not None:
                exp = dict({k: task[k] for k in EXP}, lr=s["rate"], iteration=s["accepted"])
                nodes, reference = read_run(store, plan, s["key"], exp, reference)
                if nodes[last][2] != s["displacement"] or not rule.within(nodes[last][2], s["target"], plan["tolerance"]):
                    raise ValueError("The accepted run is not within the tolerance: " + name)
                records[name] = dict(task=task, lr=s["rate"], nodes=nodes, ratio=s["ratio"])
    return plan, records, pending, failed, searches


def analyze(records, last):
    """Cells and contrasts over [order, family, measure]. Mirrors are averaged within an order first."""
    by = {}
    for r in records.values():
        t = r["task"]
        by[t["cell"], (t["rotation"], t["seed"]), t["mirror"]] = r["nodes"]
    orders = sorted({k[1] for k in by})

    def pair(fn, order):
        got = [fn(order, m) for m in (0, 1)]
        return None if any(g is None for g in got) else (got[0] + got[1]) / 2

    def stack(fn):
        got = [(o, pair(fn, o)) for o in orders]
        keep = [o for o, v in got if v is not None]
        return (np.stack([v for _, v in got if v is not None]), keep) if keep else (None, [])

    def final(cell):
        return lambda o, m: by[cell, o, m][last][0] if (cell, o, m) in by else None

    def slope(o, m):
        points = [(by[c, o, m][last][2], by[c, o, m][last][0]) for c in LADDER if (c, o, m) in by]
        return pr.slope(points) if len(points) == len(LADDER) else None
    cells = {c: stack(final(c)) for c in CELLS if any(k[0] == c for k in by)}
    diffs = {name: minus(cells[a], cells[b]) for name, (a, b) in CONTRASTS.items() if a in cells and b in cells}
    if all(c in cells for c in LADDER):
        diffs[SLOPE] = stack(slope)
    moved = {c: float(np.mean([n[last][2] for (cell, _, _), n in by.items() if cell == c])) for c in cells}
    return orders, cells, diffs, moved


def minus(x, y):
    (u, ou), (v, ov) = x, y
    keep = [o for o in ou if o in ov]
    if u is None or v is None or not keep:
        return None, []
    return u[[ou.index(o) for o in keep]] - v[[ov.index(o) for o in keep]], keep


def read(item, measure):
    x, keep = item
    return None if x is None else pr.interval(x[:, :, [ALL.index(measure)]], keep)


def predictions(diffs, measure="Rebind", sign=-1):
    """The registered words of every prediction. ``sign`` is +1 for a measure that a deficit raises."""
    out = {}
    for name, contrast, s in PREDICTED:
        r = read(diffs[contrast], measure) if contrast in diffs else None
        direction = s * -sign
        out[name] = dict(contrast=contrast, predicted="negative" if direction < 0 else "positive", verdict=UNREAD)
        if r is not None:
            out[name].update(r, verdict=fu.verdict(r["mean"], r["lo95"], r["hi95"], direction))
    return out


def words(diffs, measure="Rebind", sign=-1):
    """What the contrasts of one width, or of the widths read together, say about one measure."""
    got = {name: read(item, measure) for name, item in diffs.items()}

    def deficit(name):
        r = got.get(name)
        return r is not None and (r["hi95"] < 0 if sign < 0 else r["lo95"] > 0)

    def excess(name):
        r = got.get(name)
        return r is not None and (r["lo95"] > 0 if sign < 0 else r["hi95"] < 0)

    def have(*names):
        return all(got.get(n) is not None for n in names)
    gap = (UNREAD if not have(NEAR, FAR) else GAPS[0] if deficit(NEAR) and deficit(FAR) else GAPS[1] if deficit(NEAR)
           else GAPS[2] if deficit(FAR) else GAPS[3])
    distance = (UNREAD if not have(AWAY, AWAY_MUON) else DISTANCES[0] if deficit(AWAY) and deficit(AWAY_MUON)
                else DISTANCES[1] if deficit(AWAY) else DISTANCES[2] if deficit(AWAY_MUON) else DISTANCES[3])
    # The unflattened update above Muon at the same displacement: the flattening is what costs.
    flat = UNREAD if not have(SHAPE) else FLAT[0] if excess(SHAPE) else FLAT[1] if deficit(SHAPE) else FLAT[2]
    return dict(reading=rr.rule(got.get(AWAY), got.get(NEAR), sign), gap=gap, distance=distance, flattening=flat,
                muon_better_at=[n for n in (NEAR, FAR) if excess(n)], contrasts=got)


def pieces(cells, measure="Rebind"):
    """The native difference split in two ways, each an identity between trained cells on the same orders."""
    names = ("adamw_ref", "muon_ref", "muon_at_adamw", "adamw_at_muon")
    if any(c not in cells or cells[c][0] is None for c in names):
        return None
    keep = [o for o in cells[names[0]][1] if all(o in cells[c][1] for c in names)]
    if not keep:
        return None
    a, m, ms, as_ = (float(cells[c][0][[cells[c][1].index(o) for o in keep]][:, :, ALL.index(measure)].mean()) for c in names)
    return dict(orders=[s for _, s in keep], native=m - a,
                through_adamw=dict(distance=as_ - a, at_equal_displacement=m - as_),
                through_muon=dict(distance=m - ms, at_equal_displacement=ms - a))


def low_fit(cells):
    """Cells that end with Seen under the floor. Their Rebind is not a reading at equal fit."""
    return [c for c, item in cells.items() if item[0] is not None and read(item, "Seen")["mean"] < SEEN_FLOOR]


def pool(per):
    """The mean over widths of every contrast that all of them have, on the orders that all of them have."""
    out = {}
    for name in per[0]:
        if any(name not in d or d[name][0] is None for d in per):
            continue
        keep = [o for o in per[0][name][1] if all(o in d[name][1] for d in per)]
        if keep:
            out[name] = (np.mean([d[name][0][[d[name][1].index(o) for o in keep]] for d in per], axis=0), keep)
    return out


def overall(pooled, per_width):
    """The registered rule of part A on the two primary predictions. Both arguments hold predictions() results."""
    said = [pooled[p]["verdict"] for p in PRIMARY]
    if UNREAD in said:
        return UNREAD
    against = [s for s, r in per_width.items() if any(r[p]["verdict"] == fu.VERDICTS[3] for p in PRIMARY)]
    if all(w == fu.VERDICTS[0] for w in said) and not against:
        return "replicated"
    if any(w in fu.VERDICTS[2:] for w in said):
        return "not replicated"
    return "partial"


def summary(diffs):
    return {m: dict(words(diffs, m, sign), predictions=predictions(diffs, m, sign)) for m, sign in MEASURES}


def contrast_rows(diffs):
    rows = []
    for name, item in diffs.items():
        for k in ALL:
            r = read(item, k)
            if r is not None:
                rows.append([name, k, r["mean"], r["lo95"], r["hi95"], " ".join(map(str, r["orders"])), r["resampled"]])
    return ["contrast", "measure", "mean", "lo95", "hi95", "orders", "resampled"], rows


def width(size, store, out):
    """Read one width, write its tables and return its part of the readout and its contrasts."""
    plan, records, pending, failed, searches = collect(store)
    if plan["size"] != size:
        raise ValueError(f"The root given for {size} is of {plan['size']}")
    last = plan["nodes"][-1]
    due = [n for n in pending if plan["tasks"][n]["block"] in plan["default_blocks"]]
    lost = {n: s["reason"] for n, s in searches.items() if s["accepted"] is None}
    result = dict(plan=fu.digest(plan), base=plan["scale"]["group"], microbatch=plan["scale"]["microbatch"],
                  tolerance=plan["tolerance"], pending=due, pending_in_other_blocks=[n for n in pending if n not in due],
                  failed=failed, not_matched=lost, complete=not due and not failed and not lost)
    rows = []
    for name, s in sorted(searches.items()):
        for h in s["history"]:
            rows.append([name, s["cell"], s["unit"], h["iteration"], h["rate"], h["displacement"], s["target"], h["ratio"],
                         int(h["iteration"] == s["accepted"]), s["reason"]])
        if not s["history"]:
            rows.append([name, s["cell"], s["unit"], "", "", "", s["target"], "", 0, s["reason"]])
    fu.write_csv(out / "matching.csv", ["task", "cell", "unit", "run", "peak_rate", "displacement", "target", "ratio", "accepted",
                                        "end_of_search"], rows)
    print(size, plan["scale"]["group"], len(records), "runs read,", len(due), "tasks pending,", len(failed), "failed,",
          len(lost), "searches without an accepted run", lost or "")
    if not records:
        return result, None
    orders, cells, diffs, moved = analyze(records, last)
    rows = []
    for name, r in sorted(records.items()):
        t = r["task"]
        for step, (table, loss, d) in sorted(r["nodes"].items()):
            rows.append([t["cell"], t["arm"], r["lr"], t["rotation"], t["seed"], t["mirror"], step, loss, d,
                         "" if r["ratio"] is None or step != last else r["ratio"],
                         *[float(table[:, ALL.index(k)].mean()) for k in SHOWN]])
    fu.write_csv(out / "runs.csv", ["cell", "arm", "peak_rate", "rotation", "order", "mirror", "step", "train_M", "displacement",
                                    "ratio_to_target", *SHOWN], rows)
    rows = []
    for c, item in cells.items():
        for k in ALL:
            r = read(item, k)
            rows.append([c, k, *(["", "", "", "", "no order has both mirrors"] if r is None else
                                 [r["mean"], r["lo95"], r["hi95"], " ".join(map(str, r["orders"])), r["resampled"]])])
    fu.write_csv(out / "cells.csv", ["cell", "measure", "mean", "lo95", "hi95", "orders", "resampled"], rows)
    fu.write_csv(out / "contrasts.csv", *contrast_rows(diffs))
    matched = {}
    for cell in sorted({s["cell"] for s in searches.values()}, key=CELLS.index):
        mine = [s for s in searches.values() if s["cell"] == cell]
        ok = [s for s in mine if s["accepted"] is not None]
        matched[cell] = dict(units=len(ok), of=sum(t["cell"] == cell and t["block"] in plan["default_blocks"]
                                                   for t in plan["tasks"].values()),
                             runs=sum(len(s["history"]) for s in mine), rates=[s["rate"] for s in ok],
                             ratios=[s["ratio"] for s in ok])
    result.update(orders=[s for _, s in orders], matched=matched, displacement=moved,
                  seen={c: read(item, "Seen")["mean"] for c, item in cells.items() if item[0] is not None},
                  low_fit=low_fit(cells), pieces=pieces(cells), reading=summary(diffs))
    if "adamw_ref" in moved and "muon_ref" in moved:
        result["native_displacement_ratio"] = moved["muon_ref"] / moved["adamw_ref"]
    return result, diffs


def show(label, block, note=""):
    for (measure, _), kind in zip(MEASURES, ("registered", "shown", "shown")):
        v = block[measure]
        print(f"{label} {measure} ({kind}) -> {v['reading']}; gap: {v['gap']}; distance: {v['distance']}; "
              f"flattening: {v['flattening']} {note}")
        if v["muon_better_at"]:
            print("   MUON ABOVE ADAMW AT EQUAL DISPLACEMENT:", v["muon_better_at"])
        for name, r in v["predictions"].items():
            if r["verdict"] == UNREAD:
                print(f"   {name} {r['contrast']:34s} no value")
            else:
                print(f"   {name} {r['contrast']:34s} {r['mean']:+8.3f} [{r['lo95']:+.3f}, {r['hi95']:+.3f}] predicted "
                      f"{r['predicted']}: {r['verdict']}; resampled over {r['resampled']}")
        for name in OPEN:
            r = v["contrasts"].get(name)
            if r is not None:
                print(f"   -- {name:34s} {r['mean']:+8.3f} [{r['lo95']:+.3f}, {r['hi95']:+.3f}] no predicted sign")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", action="append", required=True, metavar="SIZE=DIR_OR_TAR")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    roots = dict(x.split("=", 1) for x in args.root)
    if not roots or set(roots) - set(SIZES) or len(roots) != len(args.root):
        raise ValueError("Give each width once, as one of " + " ".join(SIZES))
    result, per = dict(widths={}), {}
    for size in SIZES:
        if size in roots:
            store = fu.Store(roots[size])
            result["widths"][size], diffs = width(size, store, args.out / size)
            store.close()
            if diffs is not None:
                per[size] = diffs
    for size, block in result["widths"].items():
        if size not in per:
            continue
        note = "" if block["complete"] else "(provisional: tasks pending, failed or not matched)"
        print()
        print(size, "displacement at step 682", {c: round(v, 2) for c, v in block["displacement"].items()})
        print(size, "accepted rates and ratios to the target",
              {c: (sorted(float(f"{r:.4g}") for r in m["rates"]), [round(x, 4) for x in m["ratios"]],
                   f"{m['units']}/{m['of']} units", f"{m['runs']} runs") for c, m in block["matched"].items()})
        print(size, "Seen at step 682", {c: round(v, 1) for c, v in block["seen"].items()},
              "LOW FIT " + " ".join(block["low_fit"]) if block["low_fit"] else "")
        if block["pieces"]:
            print(size, "Rebind, native difference and its two splits", block["pieces"])
        show(size, block["reading"], note)
    new = [s for s in NEW if s in per]
    if new:
        mean = pool([per[s] for s in new])
        fu.write_csv(args.out / "new_widths" / "contrasts.csv", *contrast_rows(mean))
        block = summary(mean)
        every = len(new) == len(NEW) and all(result["widths"][s]["complete"] for s in new)
        result["new_widths"] = dict(
            widths=new, complete=every, reading=block,
            overall=overall(block["Rebind"]["predictions"],
                            {s: result["widths"][s]["reading"]["Rebind"]["predictions"] for s in new}))
        print()
        show("+".join(new), block, "" if every else "(provisional: a width is missing or not complete)")
        print("new widths together ->", result["new_widths"]["overall"])
    fu.save_json(args.out / "readout.json", result)


if __name__ == "__main__":
    main()
