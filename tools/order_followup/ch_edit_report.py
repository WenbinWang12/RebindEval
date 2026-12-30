"""Pre-specified reading of the edits of the kept end points.

    python -m tools.order_followup.ch_edit_report --root DIR_OR_TAR --out DIR

Part G of FOLLOWUP_20261230_FG.md. The root holds plan.json and runs/<unit>/{done.json,<state>.json.gz}
of ch_edit. A unit is one order and mirror of the rate ladder. Units that are not finished are listed
and left out, and an order is read when both of its mirrors are finished. Every contrast is taken
between states that were evaluated here. The family is the unit of the intervals, as in the other
reports. CPU only, NumPy only.
"""
import argparse
from pathlib import Path

import numpy as np

from . import ch_followup as fu, ch_forms_report as fr, ch_grid, ch_spectral_report as pr, ch_swap_report as sr, ch_transfer

ALL = fr.ALL
# (measure, sign of a deficit). The rules are registered on the first. The others are shown with the same rules.
MEASURES = sr.MEASURES
SHOWN = ("Seen", "Rebind", "neutral_C", MEASURES[2][0])
SEEN_FLOOR = 80.0
TAG = {1e-4: "1e-4", 5e-4: "5e-4", 1e-3: "1e-3"}
PARTITIONS = {"depth": ("d1", "d2", "d3", "d4"), "type": ("attn", "mlp")}
SHORTER = (0.75, 0.5)
# Above this many points between the evaluation here and the readout the run stored, an end point is flagged.
STORED_TOLERANCE = 1.0


def tag(cell):
    return f"{cell[0]}-lr{TAG[cell[1]]}"


def needs(plan, recipe):
    return [tag(recipe["cell"])] if "cell" in recipe else [tag(c) for c in plan["pairs"][recipe["pair"]]]


def collect(store):
    """Verified family tables of every state of every finished unit."""
    plan = store.load("plan.json")
    pid = fu.digest(plan)
    tables, extra, pending = {}, {}, []
    for unit, u in plan["units"].items():
        d = f"runs/{unit}/"
        if not store.has(d + "done.json"):
            pending.append(unit)
            continue
        done = store.load(d + "done.json")
        if done["meta"]["plan"] != pid or done["meta"]["unit"] != unit or sorted(done["result"]) != sorted(plan["states"]):
            raise ValueError("Receipt of another plan: " + unit)
        identity, reference = fu.digest([pid, unit, False]), None
        for label, recipe in plan["states"].items():
            packet = store.load(d + label + ".json.gz")
            sources = {c: done["sources"][c] for c in needs(plan, recipe)}
            if (packet["identity"] != identity or packet["label"] != label or packet["recipe"] != recipe
                    or packet["sources"] != sources or packet["receipt"] != fu.digest([identity, label, recipe, sources])):
                raise ValueError(f"State {label} does not belong to {unit}")
            grid, transfer = packet["grid"], packet["transfer"]
            if (any(v != grid[k] for k, v in ch_grid.summarize(grid["rows"]).items())
                    or ch_transfer.summarize(transfer["predictions"]) != transfer["macro"]):
                raise ValueError(f"A summary of {label} does not follow from its rows")
            if len(grid["rows"]) != 2048 or any(x["h"] != 2 * u["mirror"] - 1 for x in grid["rows"]):
                raise ValueError("Grid of the other mirror " + unit)
            far = packet["displacement"]
            if not np.isfinite([packet["monitor"], far["norm"]]).all() or len(far["by_matrix"]) != len(done["names"]):
                raise ValueError("Incomplete state " + label)
            tables[unit, label], reference = fr.family_table(packet, reference)
            extra[unit, label] = dict(monitor=packet["monitor"], norm=far["norm"], by_group=far["by_group"],
                                      macro=transfer["macro"], pooled=grid["pooled"], stored=packet.get("stored"))
    return plan, tables, extra, pending


def arrays(plan, tables):
    """[order, family, measure] of every state over the orders with both mirrors. Mirrors are averaged first."""
    by = {((u["rotation"], u["seed"]), u["mirror"]): name for name, u in plan["units"].items()}
    orders = sorted({o for o, _ in by})
    keep = [o for o in orders if all((by.get((o, m)), label) in tables for m in (0, 1) for label in plan["states"])]
    if not keep:
        return [], {}
    return keep, {label: np.stack([(tables[by[o, 0], label] + tables[by[o, 1], label]) / 2 for o in keep])
                  for label in plan["states"]}


def interval(x, keep, measure):
    return pr.interval(x[:, :, [ALL.index(measure)]], keep)


def level(x, measure):
    return float(x[:, :, ALL.index(measure)].mean())


def average(plan, extra, label, pick):
    """Mean over the finished units of one number of a state."""
    got = [pick(extra[u, label]) for u in plan["units"] if (u, label) in extra]
    return float(np.mean(got))


def scaling(plan, keep, x, extra):
    """G1. Whether an end point taken less far along its own displacement binds better."""
    out = {}
    for cell in map(tag, plan["cells"]):
        end = x["end-" + cell]
        rows = {}
        for alpha in plan["alphas"]:
            label = "end-" + cell if alpha == 1 else f"scale-{cell}-a{alpha:g}"
            rows[alpha] = dict(label=label, displacement=average(plan, extra, label, lambda e: e["norm"]),
                               train_M=average(plan, extra, label, lambda e: e["monitor"]),
                               level={k: level(x[label], k) for k in SHOWN},
                               minus_end=None if alpha == 1 else {k: interval(x[label] - end, keep, k) for k, _ in MEASURES})
        item = dict(rows=rows, measures={})
        for measure, sign in MEASURES:
            # Better means against the sign of a deficit.
            at = [a for a in SHORTER if sr.beyond(rows[a]["minus_end"][measure], -sign)
                  and rows[a]["level"]["Seen"] >= SEEN_FLOOR]
            item["measures"][measure] = dict(verdict="overshoot" if at else "no overshoot shown", at=at)
        out[cell] = item
    return out


def exchange(plan, keep, x):
    """G2. The contrasts and the words of part D on two end points and their two exchanged states."""
    out = {}
    for pair, cells in plan["pairs"].items():
        a, m = (x["end-" + tag(c)] for c in cells)
        am, ma = x[f"exchange-{pair}-adir_mlen"], x[f"exchange-{pair}-mdir_alen"]
        diffs = {"native": m - a, "direction": (m - am + ma - a) / 2, "length": (m - ma + am - a) / 2,
                 "interaction": m - am - ma + a, "direction|adamw length": ma - a, "direction|muon length": m - am,
                 "length|adamw direction": am - a, "length|muon direction": m - ma}
        seen = dict(zip(sr.ARMS, (level(v, "Seen") for v in (a, m, am, ma))))
        low = [k for k in ("adir_mlen", "mdir_alen") if seen[k] < SEEN_FLOOR]
        item = dict(seen=seen, low_fit=low, rebind=dict(zip(sr.ARMS, (level(v, "Rebind") for v in (a, m, am, ma)))),
                    measures={})
        for measure, sign in MEASURES:
            r = {c: interval(d, keep, measure) for c, d in diffs.items()}
            item["measures"][measure] = dict(
                r, verdict="not readable, an exchanged end point lost the fit" if low
                else sr.rule(r["native"], r["direction"], r["length"], sign),
                together=sr.together(r["interaction"], sign))
        out[pair] = item
    return out


def locate(native, effects, low, keep, measure, sign):
    """The registered words for one partition. ``effects`` maps each of its groups to its effect array."""
    if not sr.beyond(native, sign):
        return "no gap in these runs"
    if low:
        return "not readable, a transplant lost the fit"
    carry = [g for g, e in effects.items() if sr.beyond(interval(e, keep, measure), sign)]
    for g in carry:
        if all(sr.beyond(interval(effects[g] - e, keep, measure), sign) for h, e in effects.items() if h != g):
            return "concentrated in " + g
    return "spread" if len(carry) > 1 else "not resolved" if carry else "not located"


def transplant(plan, keep, x, extra):
    """G3. What a group of Muon's matrices does to a measure when installed in AdamW's end point and when removed from Muon's."""
    out = {}
    for pair, cells in plan["pairs"].items():
        ta, tm = (tag(c) for c in cells)
        a, m = x["end-" + ta], x["end-" + tm]
        gap = m - a
        states = {g: (f"plant-{pair}-hostA-{g}", f"plant-{pair}-hostM-{g}") for g in plan["groups"]}
        parts = {g: dict(s=x[la] - a, n=m - x[lm]) for g, (la, lm) in states.items()}
        for p in parts.values():
            p["e"] = (p["s"] + p["n"]) / 2
        seen = {g: [level(x[label], "Seen") for label in labels] for g, labels in states.items()}
        moved = {g: [average(plan, extra, "end-" + t, lambda e, g=g: e["by_group"][g]) for t in (ta, tm)]
                 for g in plan["groups"]}
        item = dict(seen=seen, displacement={g: dict(adamw=v[0], muon=v[1], ratio=v[1] / v[0]) for g, v in moved.items()},
                    measures={})
        for measure, sign in MEASURES:
            native = interval(gap, keep, measure)
            groups = {g: {k: interval(v, keep, measure) for k, v in p.items()} for g, p in parts.items()}
            partitions = {}
            for name, members in PARTITIONS.items():
                low = [g for g in members if min(seen[g]) < SEEN_FLOOR]
                total = sum(parts[g]["e"] for g in members)
                partitions[name] = dict(verdict=locate(native, {g: parts[g]["e"] for g in members}, low, keep, measure, sign),
                                        low_fit=low, sum_of_effects=interval(total, keep, measure))
            item["measures"][measure] = dict(native=native, groups=groups, partitions=partitions,
                                             other_parameters=interval(gap - parts["all"]["e"], keep, measure))
        out[pair] = item
    return out


def prediction(result):
    """In P1, the depth group where Muon moved farthest relative to AdamW has the most negative effect on Rebind."""
    item = result["P1"]
    depth = PARTITIONS["depth"]
    ratio = {g: item["displacement"][g]["ratio"] for g in depth}
    effect = {g: item["measures"]["Rebind"]["groups"][g]["e"]["mean"] for g in depth}
    far, low = max(depth, key=ratio.get), min(depth, key=effect.get)
    return dict(largest_ratio=far, most_negative_effect=low, met=far == low, ratio=ratio, effect=effect)


def stored(plan, extra):
    """Each unedited end point as evaluated here minus the readout its run stored at step 682, in points."""
    rows = []
    for (unit, label), e in sorted(extra.items()):
        if e["stored"] is None:
            continue
        old = e["stored"]
        rows.append([unit, label, 100 * (e["macro"]["seen"]["valid"] - old["macro"]["seen"]["valid"]),
                     100 * (e["macro"]["rebind"]["valid"] - old["macro"]["rebind"]["valid"]),
                     e["pooled"]["neutral_C"] - old["pooled"]["neutral_C"], e["monitor"] - old["monitor"]])
    flagged = [r[:2] for r in rows if max(abs(r[2]), abs(r[3])) > STORED_TOLERANCE]
    return rows, flagged


def line(name, r):
    return f"   {name:26s} {r['mean']:+8.3f} [{r['lo95']:+.3f}, {r['hi95']:+.3f}]"


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    store = fu.Store(args.root)
    with fr.extended():
        plan, tables, extra, pending = collect(store)
    store.close()
    keep, x = arrays(plan, tables)
    print(len(plan["units"]) - len(pending), "units read,", len(pending), "pending", pending or "",
          "; orders read:", [s for _, s in keep])
    if not keep:
        return
    note = "" if not pending else "(provisional: units pending)"
    fu.write_csv(args.out / "states.csv", ["unit", "state", "train_M", "displacement", *SHOWN],
                 [[unit, label, extra[unit, label]["monitor"], extra[unit, label]["norm"],
                   *[float(t[:, ALL.index(k)].mean()) for k in SHOWN]] for (unit, label), t in sorted(tables.items())])
    again, flagged = stored(plan, extra)
    fu.write_csv(args.out / "stored.csv", ["unit", "state", "Seen", "Rebind", "neutral_C", "train_M"], again)
    g1, g2, g3 = scaling(plan, keep, x, extra), exchange(plan, keep, x), transplant(plan, keep, x, extra)
    rows = []
    for cell, item in g1.items():
        for alpha, r in item["rows"].items():
            for k in SHOWN:
                d = (r["minus_end"] or {}).get(k)
                rows.append([cell, alpha, r["displacement"], r["train_M"], k, r["level"][k],
                             *(["", "", ""] if d is None else [d["mean"], d["lo95"], d["hi95"]])])
    fu.write_csv(args.out / "scaling.csv", ["cell", "alpha", "displacement", "train_M", "measure", "level",
                                            "minus_end", "lo95", "hi95"], rows)
    fu.write_csv(args.out / "exchange.csv", ["pair", "contrast", "measure", "mean", "lo95", "hi95"],
                 [[pair, c, measure, r["mean"], r["lo95"], r["hi95"]] for pair, item in g2.items()
                  for measure, _ in MEASURES for c, r in item["measures"][measure].items() if isinstance(r, dict)])
    fu.write_csv(args.out / "transplant.csv", ["pair", "group", "effect", "measure", "mean", "lo95", "hi95",
                                               "Seen_in_adamw_host", "Seen_in_muon_host", "displacement_ratio"],
                 [[pair, g, k, measure, r["mean"], r["lo95"], r["hi95"], *item["seen"][g], item["displacement"][g]["ratio"]]
                  for pair, item in g3.items() for measure, _ in MEASURES
                  for g, effects in item["measures"][measure]["groups"].items() for k, r in effects.items()])
    result = dict(pending=pending, complete=not pending, orders=[s for _, s in keep], stored_flagged=flagged,
                  scaling=g1, exchange=g2, transplant=g3, prediction=prediction(g3))
    fu.save_json(args.out / "readout.json", result)
    print("end points evaluated here minus their stored readout, largest absolute difference in points:",
          {k: round(max(abs(r[i]) for r in again), 3) for i, k in ((2, "Seen"), (3, "Rebind"))},
          "FLAGGED " + str(flagged) if flagged else "")
    for (measure, _), kind in zip(MEASURES, ("registered", "shown", "shown")):
        print(f"== {measure} ({kind}) {note}")
        for cell, item in g1.items():
            v = item["measures"][measure]
            print(f" G1 {cell}: {v['verdict']}", f"at alpha {v['at']}" if v["at"] else "")
            for alpha, r in item["rows"].items():
                d = r["minus_end"]
                print(f"   alpha {alpha:<5g} displacement {r['displacement']:7.2f} Seen {r['level']['Seen']:5.1f} "
                      f"{measure} {r['level'][measure]:6.2f}" + ("" if d is None else
                      f"  minus end {d[measure]['mean']:+.3f} [{d[measure]['lo95']:+.3f}, {d[measure]['hi95']:+.3f}]"))
        for pair, item in g2.items():
            v = item["measures"][measure]
            print(f" G2 {pair}: {v['verdict']}; together {v['together']}; Seen",
                  {k: round(s, 1) for k, s in item["seen"].items()})
            for c in sr.CONTRASTS:
                print(line(c, v[c]))
        for pair, item in g3.items():
            v = item["measures"][measure]
            print(f" G3 {pair}: gap {v['native']['mean']:+.3f} [{v['native']['lo95']:+.3f}, {v['native']['hi95']:+.3f}];",
                  "; ".join(f"{name}: {part['verdict']}" for name, part in v["partitions"].items()))
            for g, effects in v["groups"].items():
                d = item["displacement"][g]
                print(line(g, effects["e"]), f" install {effects['s']['mean']:+.3f} remove {effects['n']['mean']:+.3f}"
                      f"  Seen {item['seen'][g][0]:.1f}/{item['seen'][g][1]:.1f}  moved {d['adamw']:.2f}/{d['muon']:.2f}")
            for name, part in v["partitions"].items():
                print(line("sum over " + name, part["sum_of_effects"]))
            print(line("other parameters", v["other_parameters"]))
    pred = result["prediction"]
    print("prediction of part G:", "met" if pred["met"] else "not met", "- largest ratio in", pred["largest_ratio"],
          "most negative effect in", pred["most_negative_effect"])


if __name__ == "__main__":
    main()
