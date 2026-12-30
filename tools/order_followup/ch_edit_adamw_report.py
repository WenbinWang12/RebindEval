"""Pre-specified reading of the edits between AdamW's end points.

    python -m tools.order_followup.ch_edit_adamw_report --root DIR_OR_TAR --out DIR

Part I of FOLLOWUP_20261230_HI.md. The root holds plan.json and runs/<unit>/{done.json,<state>.json.gz}
of ch_edit_adamw. A unit is one order and mirror of the rate ladder. Units that are not finished are
listed and left out, and an order is read when both of its mirrors are finished. Every contrast is
taken between states that were evaluated here, with the rules of part G. The family is the unit of
the intervals. CPU only, NumPy only.
"""
import argparse
from pathlib import Path

import numpy as np

from . import ch_edit_report as er, ch_followup as fu, ch_forms_report as fr, ch_grid, ch_swap_report as sr, ch_transfer

ALL = er.ALL
MEASURES, SHOWN, SEEN_FLOOR, PARTITIONS, SHORTER = er.MEASURES, er.SHOWN, er.SEEN_FLOOR, er.PARTITIONS, er.SHORTER
# The groups that part G named for the native pair, AdamW at 1e-4 with Muon at 1e-3.
FOUND = dict(depth="d1", type="mlp")
NAMED = "concentrated in "
SAME, OTHER, OPEN, NO_GAP = "the groups of part G", "other groups", "not decided", "no gap in these runs"
# (name, group whose effect is predicted below zero, group it is compared with or None)
PREDICTED = (("L1", "d1", None), ("L2", "mlp", "attn"))


def tag(cell):
    return f"{cell[0]}-lr{cell[1]:.0e}".replace("e-0", "e-")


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


def scaling(plan, keep, x, extra):
    """Whether a farther end point, taken less far along its own displacement, binds better. The rule of G1."""
    near = x["end-" + tag(plan["cells"][0])]
    out = {}
    for cell in map(tag, plan["scaled"]):
        end = x["end-" + cell]
        rows = {}
        for alpha in plan["alphas"]:
            label = "end-" + cell if alpha == 1 else f"scale-{cell}-a{alpha:g}"
            rows[alpha] = dict(label=label, displacement=er.average(plan, extra, label, lambda e: e["norm"]),
                               train_M=er.average(plan, extra, label, lambda e: e["monitor"]),
                               level={k: er.level(x[label], k) for k in SHOWN},
                               minus_end=None if alpha == 1 else {k: er.interval(x[label] - end, keep, k) for k, _ in MEASURES},
                               # Next to the end point that stayed near the base, whatever its own distance.
                               minus_near={k: er.interval(x[label] - near, keep, k) for k, _ in MEASURES})
        item = dict(rows=rows, measures={})
        for measure, sign in MEASURES:
            # Better means against the sign of a deficit.
            at = [a for a in SHORTER if sr.beyond(rows[a]["minus_end"][measure], -sign)
                  and rows[a]["level"]["Seen"] >= SEEN_FLOOR]
            item["measures"][measure] = dict(verdict="overshoot" if at else "no overshoot shown", at=at)
        out[cell] = item
    return out


def compare(partitions):
    """Whether the two partitions name the groups that part G named for the native pair."""
    words = {name: partitions[name]["verdict"] for name in FOUND}
    if NO_GAP in words.values():
        return NO_GAP
    named = {name: w[len(NAMED):] if w.startswith(NAMED) else None for name, w in words.items()}
    if any(g is not None and g != FOUND[name] for name, g in named.items()):
        return OTHER
    return SAME if all(named[name] == FOUND[name] for name in FOUND) else OPEN


def transplant(plan, keep, x, extra):
    """What a group of the farther end point does to a measure when installed in the near one and when removed from its own."""
    out = {}
    for pair, cells in plan["pairs"].items():
        tn, tf = (tag(c) for c in cells)
        near, far = x["end-" + tn], x["end-" + tf]
        gap = far - near
        states = {g: (f"plant-{pair}-hostN-{g}", f"plant-{pair}-hostF-{g}") for g in plan["groups"]}
        parts = {g: dict(s=x[ln] - near, n=far - x[lf]) for g, (ln, lf) in states.items()}
        for p in parts.values():
            p["e"] = (p["s"] + p["n"]) / 2
        seen = {g: [er.level(x[label], "Seen") for label in labels] for g, labels in states.items()}
        moved = {g: [er.average(plan, extra, "end-" + t, lambda e, g=g: e["by_group"][g]) for t in (tn, tf)]
                 for g in plan["groups"]}
        item = dict(seen=seen, displacement={g: dict(near=v[0], far=v[1], ratio=v[1] / v[0]) for g, v in moved.items()},
                    measures={})
        for measure, sign in MEASURES:
            native = er.interval(gap, keep, measure)
            groups = {g: {k: er.interval(v, keep, measure) for k, v in p.items()} for g, p in parts.items()}
            partitions = {}
            for name, members in PARTITIONS.items():
                low = [g for g in members if min(seen[g]) < SEEN_FLOOR]
                total = sum(parts[g]["e"] for g in members)
                partitions[name] = dict(verdict=er.locate(native, {g: parts[g]["e"] for g in members}, low, keep, measure, sign),
                                        low_fit=low, sum_of_effects=er.interval(total, keep, measure))
            predicted = {}
            for name, g, other in PREDICTED:
                r = er.interval(parts[g]["e"] - (parts[other]["e"] if other else 0.), keep, measure)
                predicted[name] = dict(r, verdict=fu.verdict(r["mean"], r["lo95"], r["hi95"], sign))
            item["measures"][measure] = dict(native=native, groups=groups, partitions=partitions, predicted=predicted,
                                             against_part_G=compare(partitions),
                                             other_parameters=er.interval(gap - parts["all"]["e"], keep, measure))
        out[pair] = item
    return out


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
    plan, tables, extra, pending = collect(store)
    store.close()
    keep, x = er.arrays(plan, tables)
    print(len(plan["units"]) - len(pending), "units read,", len(pending), "pending", pending or "",
          "; orders read:", [s for _, s in keep])
    if not keep:
        return
    note = "" if not pending else "(provisional: units pending)"
    fu.write_csv(args.out / "states.csv", ["unit", "state", "train_M", "displacement", *SHOWN],
                 [[unit, label, extra[unit, label]["monitor"], extra[unit, label]["norm"],
                   *[float(t[:, ALL.index(k)].mean()) for k in SHOWN]] for (unit, label), t in sorted(tables.items())])
    again, flagged = er.stored(plan, extra)
    fu.write_csv(args.out / "stored.csv", ["unit", "state", "Seen", "Rebind", "neutral_C", "train_M"], again)
    scaled, planted = scaling(plan, keep, x, extra), transplant(plan, keep, x, extra)
    rows = []
    for cell, item in scaled.items():
        for alpha, r in item["rows"].items():
            for k in SHOWN:
                d, n = (r["minus_end"] or {}).get(k), r["minus_near"].get(k)
                rows.append([cell, alpha, r["displacement"], r["train_M"], k, r["level"][k],
                             *(["", "", ""] if d is None else [d["mean"], d["lo95"], d["hi95"]]),
                             *(["", "", ""] if n is None else [n["mean"], n["lo95"], n["hi95"]])])
    fu.write_csv(args.out / "scaling.csv", ["cell", "alpha", "displacement", "train_M", "measure", "level",
                                            "minus_end", "lo95", "hi95", "minus_near_end", "near_lo95", "near_hi95"], rows)
    fu.write_csv(args.out / "transplant.csv", ["pair", "group", "effect", "measure", "mean", "lo95", "hi95",
                                               "Seen_in_near_host", "Seen_in_far_host", "displacement_ratio"],
                 [[pair, g, k, measure, r["mean"], r["lo95"], r["hi95"], *item["seen"][g], item["displacement"][g]["ratio"]]
                  for pair, item in planted.items() for measure, _ in MEASURES
                  for g, effects in item["measures"][measure]["groups"].items() for k, r in effects.items()])
    result = dict(pending=pending, complete=not pending, orders=[s for _, s in keep], stored_flagged=flagged,
                  scaling=scaled, transplant=planted)
    fu.save_json(args.out / "readout.json", result)
    print("end points evaluated here minus their stored readout, largest absolute difference in points:",
          {k: round(max(abs(r[i]) for r in again), 3) for i, k in ((2, "Seen"), (3, "Rebind"))},
          "FLAGGED " + str(flagged) if flagged else "")
    for (measure, _), kind in zip(MEASURES, ("registered", "shown", "shown")):
        print(f"== {measure} ({kind}) {note}")
        for cell, item in scaled.items():
            v = item["measures"][measure]
            print(f" scaling {cell}: {v['verdict']}", f"at alpha {v['at']}" if v["at"] else "")
            for alpha, r in item["rows"].items():
                d, n = r["minus_end"], r["minus_near"][measure]
                print(f"   alpha {alpha:<5g} displacement {r['displacement']:7.2f} Seen {r['level']['Seen']:5.1f} "
                      f"{measure} {r['level'][measure]:6.2f}" + ("" if d is None else
                      f"  minus end {d[measure]['mean']:+.3f} [{d[measure]['lo95']:+.3f}, {d[measure]['hi95']:+.3f}]")
                      + f"  minus near end {n['mean']:+.3f} [{n['lo95']:+.3f}, {n['hi95']:+.3f}]")
        for pair, item in planted.items():
            v = item["measures"][measure]
            print(f" transplant {pair}: gap {v['native']['mean']:+.3f} [{v['native']['lo95']:+.3f}, {v['native']['hi95']:+.3f}];",
                  "; ".join(f"{name}: {part['verdict']}" for name, part in v["partitions"].items()),
                  "; against part G:", v["against_part_G"],
                  "; predictions:", ", ".join(f"{name} {r['verdict']}" for name, r in v["predicted"].items()))
            for g, effects in v["groups"].items():
                d = item["displacement"][g]
                print(line(g, effects["e"]), f" install {effects['s']['mean']:+.3f} remove {effects['n']['mean']:+.3f}"
                      f"  Seen {item['seen'][g][0]:.1f}/{item['seen'][g][1]:.1f}  moved {d['near']:.2f}/{d['far']:.2f}")
            for name, part in v["partitions"].items():
                print(line("sum over " + name, part["sum_of_effects"]))
            print(line("other parameters", v["other_parameters"]))


if __name__ == "__main__":
    main()
