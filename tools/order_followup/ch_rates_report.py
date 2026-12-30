"""Pre-specified reading of the rate ladder.

    python -m tools.order_followup.ch_rates_report --root DIR_OR_TAR --out DIR

Part F of FOLLOWUP_20261230_FG.md. The root has the layout of part C, so the registered collector
of part C verifies and reads it. Two questions are read at step 682 on Rebind: whether AdamW loses
Rebind as it moves farther, and whether Muon stays below AdamW at Muon's own displacement. Neutral
C and the class of part E are shown next to it. CPU only, NumPy only.
"""
import argparse
from pathlib import Path

import numpy as np

from . import ch_followup as fu, ch_forms as forms, ch_forms_report as fr, ch_spectral_report as pr

ALL = fr.ALL
ADAMW = (1e-4, 2e-4, 3e-4)
MUON = (5e-4, 1e-3)
# The sign is the direction in which a deficit moves the measure.
MEASURES = (("Rebind", -1), ("neutral_C", -1), (forms.PRIMARY, +1))
SHOWN = ("Seen", "Rebind", "neutral_C", forms.PRIMARY)
SEEN_FLOOR = 80.0
SLOPE, GAP = "slope:adamw", "at muon 1e-3: muon - adamw"
# What is read in their place when one of them cannot be read in as many orders.
SLOPE2, GAP2 = "slope:adamw, 1e-4 and 2e-4", "at muon 5e-4: muon - adamw"
# Contrast, predicted sign on Rebind.
PREDICTED = ((SLOPE, -1), (GAP, -1), ("final:muon@5e-4 - adamw@1e-4", -1), ("final:muon@1e-3 - adamw@1e-4", -1))
WORDS = ("distance and family", "family", "distance", "neither shown", "not readable")


def tag(lr):
    return f"{lr:.0e}".replace("e-0", "e-")


def collect(store):
    """Verified readouts of every finished run, the unfinished runs and the runs whose training failed."""
    with fr.extended():
        plan, records, pending = pr.collect(store)
    failed = [k for k in pending if store.has(f"runs/{k}/diverged.json")]
    return plan, records, [k for k in pending if k not in failed], failed


def analyze(records, last):
    """Cells and contrasts over [order, family, measure]. Mirrors are averaged within an order first."""
    by = {}
    for r in records.values():
        e = r["exp"]
        by[e["arm"], e["lr"], e["rotation"], e["seed"], e["mirror"]] = r["nodes"]
    orders = sorted({k[2:4] for k in by})

    def pair(fn, order):
        got = [fn(order, m) for m in (0, 1)]
        return None if any(g is None for g in got) else (got[0] + got[1]) / 2

    def stack(fn):
        got = [(o, pair(fn, o)) for o in orders]
        keep = [o for o, v in got if v is not None]
        return (np.stack([v for _, v in got if v is not None]), keep) if keep else (None, [])

    def final(a, lr):
        return lambda o, m: by[(a, lr, *o, m)][last][0] if (a, lr, *o, m) in by else None

    def equal(a, lr):
        def fn(o, m):
            c = pr.crossing(by[(a, lr, *o, m)]) if (a, lr, *o, m) in by else dict(status="missing")
            return c["table"] if c["status"] == "crossed" else None
        return fn

    def ladder(o, m, rates=ADAMW):
        """AdamW's points of one order and mirror: displacement and family table at the last step."""
        return [(by[("adamw", lr, *o, m)][last][2], by[("adamw", lr, *o, m)][last][0]) for lr in rates
                if ("adamw", lr, *o, m) in by]

    def slope(rates):
        def fn(o, m):
            points = ladder(o, m, rates)
            return pr.slope(points) if len(points) == len(rates) else None
        return fn

    def adamw_at(lr):
        """AdamW at the displacement of Muon at ``lr``, same order and mirror, between its own rates."""
        def fn(o, m):
            points = ladder(o, m)
            if ("muon", lr, *o, m) not in by or len(points) < 2:
                return None
            return pr.at_displacement(points, by[("muon", lr, *o, m)][last][2])
        return fn
    cells = {}
    for a, rates in (("adamw", ADAMW), ("muon", MUON)):
        for lr in rates:
            cells["final", a, lr] = stack(final(a, lr))
            cells["equal_fit", a, lr] = stack(equal(a, lr))
    for lr in MUON:
        cells["at_muon", "adamw", lr] = stack(adamw_at(lr))

    def minus(x, y):
        (u, ou), (v, ov) = x, y
        keep = [o for o in ou if o in ov]
        if u is None or v is None or not keep:
            return None, []
        return u[[ou.index(o) for o in keep]] - v[[ov.index(o) for o in keep]], keep
    diffs = {SLOPE: stack(slope(ADAMW)), SLOPE2: stack(slope(ADAMW[:2]))}
    for lr in MUON:
        diffs[f"at muon {tag(lr)}: muon - adamw"] = minus(cells["final", "muon", lr], cells["at_muon", "adamw", lr])
    for reading in ("final", "equal_fit"):
        for (a, hi), (b, lo) in ((("muon", 1e-3), ("adamw", 1e-4)), (("muon", 5e-4), ("adamw", 1e-4)),
                                 (("adamw", 2e-4), ("adamw", 1e-4)), (("adamw", 3e-4), ("adamw", 1e-4)),
                                 (("adamw", 3e-4), ("adamw", 2e-4)), (("muon", 1e-3), ("muon", 5e-4))):
            diffs[f"{reading}:{a}@{tag(hi)} - {b}@{tag(lo)}"] = minus(cells[reading, a, hi], cells[reading, b, lo])
    moved = {}
    for (a, lr, *_), nodes in by.items():
        moved.setdefault((a, lr), []).append(nodes[last][2])
    inside = {tag(lr): [sum(adamw_at(lr)(o, m) is not None for o in orders for m in (0, 1)),
                        sum(("muon", lr, *o, m) in by for o in orders for m in (0, 1))] for lr in MUON}
    return orders, cells, diffs, {k: float(np.mean(v)) for k, v in moved.items()}, inside


def read(item, measure):
    x, keep = item
    return None if x is None else pr.interval(x[:, :, [ALL.index(measure)]], keep)


def rule(slope, gap, sign=-1):
    """The registered words. ``sign`` is +1 for a measure that a deficit raises."""
    if slope is None or gap is None:
        return WORDS[4]

    def beyond(r):
        return r["hi95"] < 0 if sign < 0 else r["lo95"] > 0
    distance, family = beyond(slope), beyond(gap)
    return WORDS[0] if distance and family else WORDS[1] if family else WORDS[2] if distance else WORDS[3]


def chosen(got, first, second):
    """The registered contrast, or its substitute when that one can be read in more orders."""
    def orders(name):
        return 0 if got[name] is None else len(got[name]["orders"])
    return second if orders(second) > orders(first) else first


def verdicts(diffs):
    out = {}
    for measure, sign in MEASURES:
        got = {name: read(item, measure) for name, item in diffs.items()}
        slope, gap = chosen(got, SLOPE, SLOPE2), chosen(got, GAP, GAP2)
        out[measure] = dict(verdict=rule(got[slope], got[gap], sign), read_from=dict(slope=slope, gap=gap), contrasts=got,
                            predicted={name: "not readable" if got[name] is None else
                                       fu.verdict(got[name]["mean"], got[name]["lo95"], got[name]["hi95"], s * -sign)
                                       for name, s in PREDICTED})
    return out


def low_fit(cells):
    """Cells that end with Seen under the floor. Their Rebind is not a reading at equal fit."""
    out = []
    for (reading, a, lr), item in cells.items():
        r = read(item, "Seen") if reading == "final" else None
        if r is not None and r["mean"] < SEEN_FLOOR:
            out.append(f"{a}@{tag(lr)}")
    return out


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    store = fu.Store(args.root)
    plan, records, pending, failed = collect(store)
    store.close()
    print(len(records), "runs read,", len(pending), "pending,", len(failed), "with failed training", failed or "")
    if not records:
        return
    last = plan["nodes"][-1]
    orders, cells, diffs, moved, inside = analyze(records, last)
    runs = []
    for key, r in sorted(records.items()):
        e, c = r["exp"], pr.crossing(r["nodes"])
        head = [e["arm"], e["lr"], e["rotation"], e["seed"], e["mirror"]]
        for step, (table, loss, d) in sorted(r["nodes"].items()):
            runs.append([*head, step, loss, d, *[float(table[:, ALL.index(k)].mean()) for k in SHOWN]])
        if c["status"] == "crossed":
            runs.append([*head, f"equal fit {c['left']}-{c['right']} w={c['weight']:.4f}", pr.TARGET, c["moved"],
                         *[float(c["table"][:, ALL.index(k)].mean()) for k in SHOWN]])
        else:
            runs.append([*head, "equal fit: " + c["status"], "", "", *[""] * len(SHOWN)])
    fu.write_csv(args.out / "runs.csv", ["arm", "lr", "rotation", "order", "mirror", "step", "train_M", "displacement", *SHOWN], runs)
    rows = []
    for (reading, a, lr), item in cells.items():
        for k in ALL:
            r = read(item, k)
            rows.append([reading, a, lr, k, *(["", "", "", "", "no order has both mirrors"] if r is None else
                                              [r["mean"], r["lo95"], r["hi95"], " ".join(map(str, r["orders"])), r["resampled"]])])
    fu.write_csv(args.out / "cells.csv", ["reading", "arm", "lr", "measure", "mean", "lo95", "hi95", "orders", "resampled"], rows)
    rows = []
    for name, item in diffs.items():
        for k in ALL:
            r = read(item, k)
            if r is not None:
                rows.append([name, k, r["mean"], r["lo95"], r["hi95"], " ".join(map(str, r["orders"])), r["resampled"]])
    fu.write_csv(args.out / "contrasts.csv", ["contrast", "measure", "mean", "lo95", "hi95", "orders", "resampled"], rows)
    result = dict(pending=pending, failed=failed, complete=not pending and not failed, orders=[s for _, s in orders],
                  displacement={f"{a}@{tag(lr)}": v for (a, lr), v in sorted(moved.items())},
                  muon_inside_adamw_range=inside, low_fit=low_fit(cells), reading=verdicts(diffs))
    fu.save_json(args.out / "readout.json", result)
    note = "" if result["complete"] else "(provisional: runs pending or failed)"
    print("mean displacement at step 682", {k: round(v, 2) for k, v in result["displacement"].items()})
    print("Seen at step 682", {f"{a}@{tag(lr)}": round(read(item, "Seen")["mean"], 1)
                               for (reading, a, lr), item in cells.items() if reading == "final" and item[0] is not None},
          "LOW FIT " + " ".join(result["low_fit"]) if result["low_fit"] else "")
    print("runs in which Muon's displacement lies inside AdamW's range, of the runs of that Muon cell:", inside)
    for (measure, _), kind in zip(MEASURES, ("registered", "shown", "shown")):
        v = result["reading"][measure]
        print(f"{measure} ({kind}) -> {v['verdict']} {note}; predictions:",
              ", ".join(f"{name} {word}" for name, word in v["predicted"].items()))
        if v["read_from"] != dict(slope=SLOPE, gap=GAP):
            print("   SUBSTITUTE READING, verdict taken from", v["read_from"])
        for name, r in v["contrasts"].items():
            if r is None:
                print(f"   {name:36s} no value")
            else:
                print(f"   {name:36s} {r['mean']:+8.3f} [{r['lo95']:+.3f}, {r['hi95']:+.3f}] resampled over", r["resampled"])


if __name__ == "__main__":
    main()
