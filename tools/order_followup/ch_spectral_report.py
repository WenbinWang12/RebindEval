"""Pre-specified reading of the spectral exponent by step size grid. See FOLLOWUP_20261229.md, part C.

    python -m tools.order_followup.ch_spectral_report --root DIR_OR_TAR --out DIR

The root holds plan.json and runs/<key>/{done.json,step_<n>.json.gz} of ch_spectral. Runs that
are not finished are listed and left out. Three readings of every arm are written: at step 682,
at equal training loss, and at the hidden displacement of the AdamW run of the same order and
mirror. The contrasts and the wording of the verdict were committed before any run. CPU only.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from . import ch_followup as fu

TARGET = 0.01
FLOOR = 1e-7
SPECTRAL = ("muon", "p0", "p025", "p05", "p1")
PRIMARY = ("neutral_C", "Rebind")
SHOWN = ("Seen", "Rebind", "Rebind_minus_Seen", "C", "H", "neutral_C")


def collect(store):
    """Verified readouts of every finished run: records[key] = dict(exp, nodes={step: (table, loss, moved)})."""
    plan = store.load("plan.json")
    nodes, records, pending, reference = plan["nodes"], {}, [], None
    for key, exp in plan["jobs"].items():
        d = f"runs/{key}/"
        if not store.has(d + "done.json"):
            pending.append(key)
            continue
        done = store.load(d + "done.json")
        meta = done["meta"]
        if meta["experiment"] != exp or meta["key"] != key or meta["plan"] != fu.digest(plan):
            raise ValueError("Receipt of another plan: " + key)
        identity = fu.digest([fu.digest(plan), key, False])
        last, out = store.load(d + f"step_{nodes[-1]}.json.gz")["metrics"], {}
        for node in nodes:
            label = f"step_{node}"
            packet = store.load(d + label + ".json.gz")
            fu.check_packet(packet, identity, label, node)
            log, summary = packet["metrics"], done["result"][label]
            if log != last[:node] or packet["monitor"] != summary["monitor"]:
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
        records[key] = dict(exp=exp, nodes=out)
    return plan, records, pending


def crossing(nodes):
    """Equal-fit reading of one run: the first readout interval in which training M falls to TARGET.

    Interpolates linearly in log loss, as the earlier equal-fit readings of this project do.
    """
    steps = sorted(nodes)
    if nodes[steps[0]][1] <= TARGET:
        return dict(status="before first readout")
    for a, b in zip(steps, steps[1:]):
        (ta, la, da), (tb, lb, db) = nodes[a], nodes[b]
        if la > TARGET >= lb:
            x, y = math.log(la), math.log(max(lb, FLOOR))
            w = (x - math.log(TARGET)) / (x - y)
            return dict(status="crossed", left=a, right=b, weight=w, step=a + w * (b - a),
                        table=ta + w * (tb - ta), moved=da + w * (db - da))
    return dict(status="not reached")


def at_displacement(points, target):
    """Family table of one arm at a displacement, interpolated in log displacement across its rates."""
    points = sorted(points, key=lambda p: p[0])
    if not points[0][0] <= target <= points[-1][0]:
        return None
    for (da, ta), (db, tb) in zip(points, points[1:]):
        if da <= target <= db:
            w = 0. if db == da else (math.log(target) - math.log(da)) / (math.log(db) - math.log(da))
            return ta + w * (tb - ta)
    return None


def slope(points):
    """Least-squares slope of every family measure on log displacement across the rates of one arm."""
    x = np.log([d for d, _ in points])
    y = np.stack([t for _, t in points])
    x = x - x.mean()
    return np.tensordot(x, y - y.mean(0), axes=(0, 0)) / float(x @ x)


def analyze(records, last):
    """Cells over [order, family, measure] for the three readings, and the registered contrasts."""
    by = {}
    for key, r in records.items():
        e = r["exp"]
        by[e["arm"], e["lr"], e["rotation"], e["seed"], e["mirror"]] = r["nodes"]
    orders = sorted({k[2:4] for k in by})
    full = [o for o in orders if all((a, lr, *o, m) in by for a, lr, *_ in by for m in (0, 1))]
    arms = sorted({k[:2] for k in by}, key=lambda c: (c[0], c[1]))

    def pair(fn, order):
        """Mean over the two mirrors of fn(mirror), or None when either mirror has no value."""
        got = [fn(order, m) for m in (0, 1)]
        return None if any(g is None for g in got) else (got[0] + got[1]) / 2

    def stack(fn):
        """[order, family, measure] over the orders in which fn is defined, with those orders."""
        got = [(o, pair(fn, o)) for o in orders]
        keep = [o for o, v in got if v is not None]
        return (np.stack([v for _, v in got if v is not None]), keep) if keep else (None, [])

    def final(a, lr):
        return lambda o, m: by[(a, lr, *o, m)][last][0] if (a, lr, *o, m) in by else None

    def equal(a, lr):
        def fn(o, m):
            c = crossing(by[(a, lr, *o, m)]) if (a, lr, *o, m) in by else dict(status="missing")
            return c["table"] if c["status"] == "crossed" else None
        return fn

    def matched(a, anchor):
        def fn(o, m):
            if anchor(o, m) is None:
                return None
            pts = [(by[(b, lr, *o, m)][last][2], by[(b, lr, *o, m)][last][0]) for b, lr in arms
                   if b == a and (b, lr, *o, m) in by]
            return at_displacement(pts, anchor(o, m)) if len(pts) >= 2 else None
        return fn

    def moved(a, lr):
        return lambda o, m: by[(a, lr, *o, m)][last][2] if (a, lr, *o, m) in by else None

    def slopes(a):
        def fn(o, m):
            pts = [(by[(b, lr, *o, m)][last][2], by[(b, lr, *o, m)][last][0]) for b, lr in arms
                   if b == a and (b, lr, *o, m) in by]
            return slope(pts) if len(pts) >= 3 else None
        return fn
    cells = {}
    for a, lr in arms:
        cells["final", a, lr] = stack(final(a, lr))
        cells["equal_fit", a, lr] = stack(equal(a, lr))
    adamw = [c for c in arms if c[0] == "adamw"]
    anchors = {}
    if adamw:
        anchors["adamw"] = moved(*adamw[0])
    if ("muon", 5e-4) in arms:
        anchors["muon5e-4"] = moved("muon", 5e-4)
    for name, anchor in anchors.items():
        for a in SPECTRAL:
            if any(b == a for b, _ in arms):
                cells["at_" + name, a, None] = stack(matched(a, anchor))
    for a in SPECTRAL:
        if sum(b == a for b, _ in arms) >= 3:
            cells["slope", a, None] = stack(slopes(a))

    def minus(x, y):
        (u, ou), (v, ov) = x, y
        keep = [o for o in ou if o in ov]
        if u is None or v is None or not keep:
            return None, []
        return u[[ou.index(o) for o in keep]] - v[[ov.index(o) for o in keep]], keep
    diffs = {}
    rates = sorted({lr for a, lr in arms if a in SPECTRAL})
    for reading in ("final", "equal_fit"):
        for lr in rates:
            for hi, lo in (("p1", "muon"), ("p05", "muon"), ("p1", "p05"), ("p025", "muon"), ("p0", "muon")):
                if (reading, hi, lr) in cells and (reading, lo, lr) in cells:
                    diffs[f"{reading}:{hi}-{lo}@{lr:g}"] = minus(cells[reading, hi, lr], cells[reading, lo, lr])
        if adamw:
            for a, lr in arms:
                if a != "adamw":
                    diffs[f"{reading}:{a}@{lr:g}-adamw"] = minus(cells[reading, a, lr], cells[(reading, *adamw[0])])
    for name in anchors:
        for hi, lo in (("p1", "muon"), ("p05", "muon"), ("p025", "muon")):
            if ("at_" + name, hi, None) in cells and ("at_" + name, lo, None) in cells:
                diffs[f"at_{name}:{hi}-{lo}"] = minus(cells["at_" + name, hi, None], cells["at_" + name, lo, None])
        if adamw:
            for a in SPECTRAL:
                if ("at_" + name, a, None) in cells:
                    diffs[f"at_{name}:{a}-adamw"] = minus(cells["at_" + name, a, None], cells[("final", *adamw[0])])
    for a in SPECTRAL:
        if ("slope", a, None) in cells:
            diffs[f"slope:{a}"] = cells["slope", a, None]
    have = [diffs[f"slope:{a}"] for a in ("muon", "p05", "p1") if f"slope:{a}" in diffs and diffs[f"slope:{a}"][0] is not None]
    if len(have) == 3 and len({tuple(o) for _, o in have}) == 1:
        diffs["slope:mean of muon, p05, p1"] = (np.mean([x for x, _ in have], axis=0), have[0][1])
    return orders, full, arms, by, cells, diffs


def interval(x, keep):
    """Mean and interval of an [order, family, 1] array. One order alone is resampled over families only."""
    if x is None:
        return None
    strata = sorted({r for r, _ in keep})
    counts = [sum(r == k for r, _ in keep) for k in strata]
    if len(strata) == 2 and counts[0] == counts[1]:
        y, basis = x, "families and orders" if counts[0] > 1 else "families, one order per rotation"
    else:
        y, basis = np.concatenate([x.mean(0, keepdims=True)] * 2), "families only"
    lo, hi = fu.intervals(y)[0]
    return dict(mean=float(x.mean()), lo95=float(lo), hi95=float(hi), orders=[s for _, s in keep], resampled=basis)


def read(diffs, name, measure):
    if name not in diffs or diffs[name][0] is None:
        return None
    x, keep = diffs[name]
    return interval(x[:, :, [fu.KEYS.index(measure)]], keep)


def verdict(diffs):
    """The registered reading: spectral shape at matched displacement, and step size within arms."""
    out = {}
    for m in PRIMARY:
        shape = read(diffs, "at_adamw:p1-muon", m)
        middle = read(diffs, "at_adamw:p05-muon", m)
        size = read(diffs, "slope:mean of muon, p05, p1", m)
        if shape is None or size is None:
            out[m] = dict(shape=shape, middle=middle, size=size, verdict="not readable yet")
            continue
        s = shape["lo95"] > 0 and (middle is None or 0 <= middle["mean"] <= shape["mean"] or middle["lo95"] > 0)
        z = size["hi95"] < 0
        word = ("spectral shape and step size both matter" if s and z else "spectral shape" if s
                else "step size" if z else "no ordered effect of either")
        out[m] = dict(shape=shape, middle=middle, size=size, verdict=word)
    return out


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    store = fu.Store(args.root)
    plan, records, pending = collect(store)
    store.close()
    core = [k for k in pending if plan["jobs"][k]["block"] == "core"]
    print(len(records), "runs read,", len(core), "core and", len(pending) - len(core), "extension runs pending")
    if not records:
        return
    last = plan["nodes"][-1]
    orders, full, arms, by, cells, diffs = analyze(records, last)
    runs = []
    for (a, lr, r, s, m), nodes in sorted(by.items()):
        c = crossing(nodes)
        for step, (table, loss, moved) in sorted(nodes.items()):
            runs.append([a, lr, r, s, m, step, loss, moved, *[float(table[:, fu.KEYS.index(k)].mean()) for k in SHOWN]])
        if c["status"] == "crossed":
            runs.append([a, lr, r, s, m, f"equal fit {c['left']}-{c['right']} w={c['weight']:.4f}", TARGET, c["moved"],
                         *[float(c["table"][:, fu.KEYS.index(k)].mean()) for k in SHOWN]])
        else:
            runs.append([a, lr, r, s, m, "equal fit: " + c["status"], "", "", *[""] * len(SHOWN)])
    fu.write_csv(args.out / "runs.csv", ["arm", "lr", "rotation", "order", "mirror", "step", "train_M", "displacement",
                                         *SHOWN], runs)
    rows = []
    for (reading, a, lr), (x, keep) in cells.items():
        for k in fu.KEYS:
            r = None if x is None else interval(x[:, :, [fu.KEYS.index(k)]], keep)
            rows.append([reading, a, "" if lr is None else lr, k,
                         *(["", "", "", "", "no order has both mirrors"] if r is None else
                           [r["mean"], r["lo95"], r["hi95"], " ".join(map(str, r["orders"])), r["resampled"]])])
    fu.write_csv(args.out / "cells.csv", ["reading", "arm", "lr", "measure", "mean", "lo95", "hi95", "orders", "resampled"], rows)
    rows = []
    for name in diffs:
        for k in fu.KEYS:
            r = read(diffs, name, k)
            if r is not None:
                rows.append([name, k, r["mean"], r["lo95"], r["hi95"], " ".join(map(str, r["orders"])), r["resampled"]])
    fu.write_csv(args.out / "contrasts.csv", ["contrast", "measure", "mean", "lo95", "hi95", "orders", "resampled"], rows)
    result = dict(pending=pending, complete_core=not core, orders=[s for _, s in orders],
                  orders_with_every_arm=[s for _, s in full], reading=verdict(diffs))
    fu.save_json(args.out / "readout.json", result)
    for m, v in result["reading"].items():
        print(m, "->", v["verdict"], "" if result["complete_core"] else "(provisional, core runs pending)")
        for name in ("shape", "middle", "size"):
            if v[name]:
                print(f"   {name:6s} {v[name]['mean']:+.3f} [{v[name]['lo95']:+.3f}, {v[name]['hi95']:+.3f}] resampled over",
                      v[name]["resampled"])


if __name__ == "__main__":
    main()
