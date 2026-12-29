"""Pre-specified reading of the direction-by-length runs. See FOLLOWUP_20261230.md, part D.

    python -m tools.order_followup.ch_swap_report --root DIR_OR_TAR --out DIR [--rerun ROOT_OF_PART_C]

The root holds plan.json and runs/<key>/{done.json,step_<n>.json.gz,spectrum_682.json.gz} of
ch_swap. Runs that are not finished are listed and left out. An order is read when its eight
runs are finished. The contrasts, the rule and its words were committed before any run. With
--rerun the two native arms are compared with the same cells of part C, which shows how far two
runs of one cell differ. CPU only.
"""
import argparse
from pathlib import Path

import numpy as np

from . import ch_followup as fu, ch_forms as forms, ch_forms_report as fr, ch_spectral_report as pr

ARMS = ("adamw", "muon", "adir_mlen", "mdir_alen")
ALL = fr.ALL
# (measure, sign of a deficit). The rule is registered on the first. The others are shown with the same rule.
MEASURES = (("Rebind", -1), ("neutral_C", -1), (forms.PRIMARY, +1))
READINGS = ("final", "equal_fit")
CONTRASTS = ("native", "direction", "length", "interaction", "direction|adamw length", "direction|muon length",
             "length|adamw direction", "length|muon direction")
# The two directional predictions of part D. The length has none.
PREDICTED = ("native", "direction")
SEEN_FLOOR = 80.0
# Above this relative difference between the length taken and the length due, the report says so.
LENGTH_TOLERANCE = 1e-3
# A factor counts as varied when the two movements differ this much in every arm: their cosine is
# below the ceiling, and the two lengths of a typical matrix differ by more than the band.
COSINE_CEILING, RATIO_BAND = 0.9, 1.25
SHOWN = ("Seen", "Rebind", "Rebind_minus_Seen", "C", "H", "neutral_C", *forms.SHOWN[:3])
MEANS = ("adamw_length", "muon_length", "applied_length", "cosine", "ratio_typical")
EXTREMES = ("ratio_min", "ratio_max", "length_error")
RANKS = ("stable_rank", "entropy_rank")


def collect(store):
    """Verified readouts of every finished run: records[key] = dict(exp, nodes, steps, shape)."""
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
        rate = plan["rates"][plan["arms"][exp["arm"]]["length"]]
        last, out = store.load(d + f"step_{nodes[-1]}.json.gz")["metrics"], {}
        for node in nodes:
            label = f"step_{node}"
            packet = store.load(d + label + ".json.gz")
            fu.check_packet(packet, identity, label, node)
            log, summary = packet["metrics"], done["result"][label]
            if log != last[:node] or packet["monitor"] != summary["monitor"]:
                raise ValueError("Readout is not on the final trajectory " + key + " " + label)
            for i, row in enumerate(log):
                if (row["arm"] != exp["arm"] or row["lr"] != rate * plan["factor"][i]
                        or row["aux_lr"] != plan["aux_lr"] * plan["factor"][i]):
                    raise ValueError(f"Policy or rate differs from the plan at update {i + 1} of {key}")
            rows = packet["grid"]["rows"]
            if len(rows) != 2048 or any(x["h"] != 2 * exp["mirror"] - 1 for x in rows):
                raise ValueError("Grid of the other mirror " + key)
            table, reference = fr.family_table(packet, reference)
            out[node] = (table, packet["monitor"], packet["displacement"]["norm"])
        audit = [row["audit"] for row in last]
        steps = {k: float(np.mean([x[k] for x in audit])) for k in MEANS}
        steps.update(ratio_min=min(x["ratio_min"] for x in audit), ratio_max=max(x["ratio_max"] for x in audit),
                     length_error=max(x["length_error"] for x in audit))
        shape = None
        if store.has(d + "spectrum_682.json.gz"):
            got = store.load(d + "spectrum_682.json.gz")
            if got["identity"] != identity:
                raise ValueError("Spectrum of another run: " + key)
            moved = [r for r in got.get("rows", ()) if r["fro"] > 0]
            if moved:
                shape = {k: float(np.mean([r[k] / min(r["shape"]) for r in moved])) for k in RANKS}
                shape["top_share"] = float(np.mean([(r["top"] / r["fro"]) ** 2 for r in moved]))
        records[key] = dict(exp=exp, nodes=out, steps=steps, shape=shape)
    return plan, records, pending


def analyze(records, last):
    """The four arms and the registered contrasts over [order, family, measure], for both readings."""
    by = {}
    for r in records.values():
        e = r["exp"]
        by[e["arm"], e["rotation"], e["seed"], e["mirror"]] = r["nodes"]
    orders = sorted({k[1:3] for k in by})

    def value(reading, arm, order, mirror):
        nodes = by.get((arm, *order, mirror))
        if nodes is None:
            return None
        if reading == "final":
            return nodes[last][0]
        c = pr.crossing(nodes)
        return c["table"] if c["status"] == "crossed" else None
    out = {}
    for reading in READINGS:
        keep, cells = [], {a: [] for a in ARMS}
        for o in orders:
            got = {a: [value(reading, a, o, m) for m in (0, 1)] for a in ARMS}
            if any(v is None for pair in got.values() for v in pair):
                continue
            keep.append(o)
            for a in ARMS:
                cells[a].append((got[a][0] + got[a][1]) / 2)
        if not keep:
            out[reading] = None
            continue
        x = {a: np.stack(v) for a, v in cells.items()}
        a, m, am, ma = (x[k] for k in ARMS)
        diffs = {"native": m - a, "direction": (m - am + ma - a) / 2, "length": (m - ma + am - a) / 2,
                 "interaction": m - am - ma + a, "direction|adamw length": ma - a, "direction|muon length": m - am,
                 "length|adamw direction": am - a, "length|muon direction": m - ma}
        out[reading] = dict(orders=keep, cells=x, diffs=diffs)
    return orders, out


def beyond(r, sign):
    """The whole interval lies on the side of zero that ``sign`` names."""
    return sign * r["lo95"] > 0 and sign * r["hi95"] > 0


def rule(native, direction, length, sign):
    """The registered words for one measure. ``sign`` is the sign of a deficit on it."""
    if not beyond(native, sign):
        return "no native gap in these runs"
    d, n = beyond(direction, sign), beyond(length, sign)
    return "direction and length" if d and n else "direction" if d else "length" if n else "not attributed"


def together(interaction, sign):
    """Whether the two properties together cost more or less than the sum of each alone."""
    return ("more than the sum" if beyond(interaction, sign) else "less than the sum" if beyond(interaction, -sign)
            else "interval includes zero")


def read(block, contrast, measure):
    return pr.interval(block["diffs"][contrast][:, :, [ALL.index(measure)]], block["orders"])


def verdicts(readings):
    out = {}
    for reading, block in readings.items():
        if block is None:
            out[reading] = None
            continue
        seen = {a: float(block["cells"][a][:, :, ALL.index("Seen")].mean()) for a in ARMS}
        item = dict(orders=[s for _, s in block["orders"]], seen=seen,
                    low_fit=[a for a, v in seen.items() if v < SEEN_FLOOR], measures={})
        for measure, sign in MEASURES:
            r = {c: read(block, c, measure) for c in CONTRASTS}
            native = r["native"]["mean"]
            item["measures"][measure] = dict(
                r, verdict=rule(r["native"], r["direction"], r["length"], sign),
                together=together(r["interaction"], sign),
                predicted={c: fu.verdict(r[c]["mean"], r[c]["lo95"], r[c]["hi95"], sign) for c in PREDICTED},
                share_of_direction=r["direction"]["mean"] / native if native else None)
        out[reading] = item
    return out


def fit_dependent(reading):
    """Per measure, whether the words at equal fit differ from those at the last step. None when either is missing."""
    final, equal = (reading.get(k) for k in READINGS)
    if not final or not equal:
        return None
    return {m: final["measures"][m]["verdict"] != equal["measures"][m]["verdict"] for m, _ in MEASURES}


def varied(records):
    """Whether the two factors differed in these runs, from the two movements logged at every update."""
    by_arm = {}
    for a in ARMS:
        steps = [r["steps"] for r in records.values() if r["exp"]["arm"] == a]
        if steps:
            by_arm[a] = dict(cosine=float(np.mean([x["cosine"] for x in steps])),
                             total_ratio=float(np.mean([x["muon_length"] / x["adamw_length"] for x in steps])),
                             typical_ratio=float(np.mean([x["ratio_typical"] for x in steps])))
    return dict(by_arm=by_arm, direction=all(v["cosine"] < COSINE_CEILING for v in by_arm.values()),
                length=all(v["typical_ratio"] > RATIO_BAND for v in by_arm.values()))


def choose(plan, records, pending):
    """Orders of the registered reading: all four once every run is finished, the core block before that."""
    missing = {(plan["jobs"][k]["rotation"], plan["jobs"][k]["seed"]) for k in pending}
    complete = sorted({(r["exp"]["rotation"], r["exp"]["seed"]) for r in records.values()} - missing)
    core = sorted({(e["rotation"], e["seed"]) for e in plan["jobs"].values() if e["block"] == "core"})
    if not pending:
        return "four orders", complete, complete
    if all(o in complete for o in core):
        return "core", core, complete
    return "provisional", complete, complete


def rerun(records, others, last):
    """The native arms here minus the same cells of part C at the last step, as means over families."""
    cells = {}
    for r in others.values():
        e = r["exp"]
        if (e["arm"], e["lr"]) in (("adamw", 1e-4), ("muon", 1e-3)):
            cells[e["arm"], e["rotation"], e["seed"], e["mirror"]] = r["nodes"][last][0]
    rows = []
    for r in records.values():
        e = r["exp"]
        key = (e["arm"], e["rotation"], e["seed"], e["mirror"])
        if key in cells:
            rows.append([*key, *[float(v) for v in (r["nodes"][last][0] - cells[key]).mean(0)]])
    if not rows:
        return None
    d = np.array([r[4:] for r in rows])
    # Two runs of one cell differ by the sum of two independent draws.
    return dict(pairs=len(rows), rows=rows,
                spread={k: dict(mean=float(d[:, i].mean()), largest=float(np.abs(d[:, i]).max()),
                                sd_of_one_run=float(np.sqrt((d[:, i] ** 2).mean() / 2))) for i, k in enumerate(ALL)})


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rerun", help="root of part C, to compare the native arms with its cells of the same orders")
    args = p.parse_args()
    store = fu.Store(args.root)
    plan, records, pending = collect(store)
    store.close()
    blocks = {b: [k for k in pending if plan["jobs"][k]["block"] == b] for b in ("core", "extra")}
    print(len(records), "runs read,", len(blocks["core"]), "core and", len(blocks["extra"]), "extension runs pending")
    if not records:
        return
    last = plan["nodes"][-1]
    basis, use, complete = choose(plan, records, pending)
    orders, readings = analyze({k: r for k, r in records.items() if (r["exp"]["rotation"], r["exp"]["seed"]) in use}, last)
    runs = []
    for key, r in sorted(records.items()):
        e, c = r["exp"], pr.crossing(r["nodes"])
        head = [e["arm"], e["rotation"], e["seed"], e["mirror"]]
        for step, (table, loss, moved) in sorted(r["nodes"].items()):
            runs.append([*head, step, loss, moved, *[float(table[:, ALL.index(k)].mean()) for k in SHOWN]])
        if c["status"] == "crossed":
            runs.append([*head, f"equal fit {c['left']}-{c['right']} w={c['weight']:.4f}", pr.TARGET, c["moved"],
                         *[float(c["table"][:, ALL.index(k)].mean()) for k in SHOWN]])
        else:
            runs.append([*head, "equal fit: " + c["status"], "", "", *[""] * len(SHOWN)])
    fu.write_csv(args.out / "runs.csv", ["arm", "rotation", "order", "mirror", "step", "train_M", "displacement", *SHOWN], runs)
    fu.write_csv(args.out / "steps.csv", ["arm", "rotation", "order", "mirror", *MEANS, *EXTREMES, *RANKS, "top_share"],
                 [[r["exp"][k] for k in ("arm", "rotation", "seed", "mirror")] + [r["steps"][k] for k in (*MEANS, *EXTREMES)]
                  + [(r["shape"] or {}).get(k, "") for k in (*RANKS, "top_share")] for _, r in sorted(records.items())])
    rows, contrasts = [], []
    for reading, block in readings.items():
        if block is None:
            continue
        for a in ARMS:
            for k in ALL:
                r = pr.interval(block["cells"][a][:, :, [ALL.index(k)]], block["orders"])
                rows.append([reading, a, k, r["mean"], r["lo95"], r["hi95"], " ".join(map(str, r["orders"])), r["resampled"]])
        for c in CONTRASTS:
            for k in ALL:
                r = read(block, c, k)
                contrasts.append([reading, c, k, r["mean"], r["lo95"], r["hi95"], " ".join(map(str, r["orders"])), r["resampled"]])
    fu.write_csv(args.out / "cells.csv", ["reading", "arm", "measure", "mean", "lo95", "hi95", "orders", "resampled"], rows)
    fu.write_csv(args.out / "contrasts.csv", ["reading", "contrast", "measure", "mean", "lo95", "hi95", "orders", "resampled"],
                 contrasts)
    by_arm = {a: [r for r in records.values() if r["exp"]["arm"] == a] for a in ARMS}
    lengths = {a: {k: float(np.mean([r["steps"][k] for r in rs])) for k in MEANS} for a, rs in by_arm.items() if rs}
    shapes = {a: {k: float(np.mean([r["shape"][k] for r in rs if r["shape"]])) for k in (*RANKS, "top_share")}
              for a, rs in by_arm.items() if any(r["shape"] for r in rs)}
    result = dict(pending=pending, complete_core=not blocks["core"], complete_extension=not blocks["extra"],
                  orders=[s for _, s in orders], complete_orders=[s for _, s in complete], registered=basis,
                  largest_length_error=max(r["steps"]["length_error"] for r in records.values()),
                  step_lengths=lengths, factors=varied(records), displacement_shape=shapes, reading=verdicts(readings))
    result["fit_dependent"] = fit_dependent(result["reading"])
    if args.rerun:
        other = fu.Store(args.rerun)
        with fr.extended():
            _, others, _ = pr.collect(other)
        other.close()
        result["rerun"] = rerun(records, others, last)
    fu.save_json(args.out / "readout.json", result)
    print("reading on:", basis, "| orders read:", result["orders"], "| orders with all eight runs:", result["complete_orders"])
    for reading, item in result["reading"].items():
        if item is None:
            print(reading, "-> no order has every arm")
            continue
        print(reading, "orders", item["orders"], "Seen by arm", {a: round(v, 1) for a, v in item["seen"].items()},
              "LOW FIT " + " ".join(item["low_fit"]) if item["low_fit"] else "")
        for (measure, _), tag in zip(MEASURES, ("registered", "shown", "shown")):
            v = item["measures"][measure]
            print(f"  {measure} ({tag}) -> {v['verdict']}; together: {v['together']}; predictions:",
                  ", ".join(f"{c} {v['predicted'][c]}" for c in PREDICTED))
            for c in CONTRASTS:
                print(f"     {c:24s} {v[c]['mean']:+8.3f} [{v[c]['lo95']:+.3f}, {v[c]['hi95']:+.3f}] resampled over",
                      v[c]["resampled"])
    changed = [m for m, v in (result["fit_dependent"] or {}).items() if v]
    if result["fit_dependent"] is None:
        print("The two readings cannot be compared: one of them has no order with every arm.")
    elif changed:
        print("ATTRIBUTION DEPENDS ON FIT for", ", ".join(changed) + ": the words at equal fit differ from those at the last step.")
    else:
        print("The words at equal fit are those at the last step, for every measure.")
    print("mean step lengths and cosine by arm", {a: {k: round(v, 5) for k, v in x.items()} for a, x in lengths.items()})
    print("largest relative difference between the length taken and the length due:", result["largest_length_error"])
    if result["largest_length_error"] > LENGTH_TOLERANCE:
        print(f"LENGTH NOT MATCHED: above {LENGTH_TOLERANCE}. Check steps.csv before reading the contrasts.")
    factors = result["factors"]
    print("by arm: cosine of the two movements, Muon's total length over AdamW's, and the factor between the two "
          "lengths of a typical matrix", {a: {k: round(v, 4) for k, v in x.items()} for a, x in factors["by_arm"].items()})
    for name, limit in (("direction", f"the cosine is not below {COSINE_CEILING} in every arm"),
                        ("length", f"the two lengths of a typical matrix are within a factor of {RATIO_BAND} in some arm")):
        if not factors[name]:
            print(f"{name.upper()} HARDLY VARIED: {limit}. A null of its contrast says nothing.")
    if shapes:
        print("displacement at step 682, mean over matrices, ranks as fractions of the full rank",
              {a: {k: round(v, 4) for k, v in x.items()} for a, x in shapes.items()})
    if result.get("rerun"):
        s = result["rerun"]["spread"]
        print("rerun against part C,", result["rerun"]["pairs"], "pairs:",
              {k: {n: round(v, 3) for n, v in s[k].items()} for k in ("Seen", "Rebind", "neutral_C", forms.PRIMARY)})


if __name__ == "__main__":
    main()
