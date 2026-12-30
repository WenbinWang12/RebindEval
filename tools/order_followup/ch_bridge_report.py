"""Pre-specified reading of the momentum-by-division runs. See FOLLOWUP_20261230_HI.md, part H.

    python -m tools.order_followup.ch_bridge_report --root DIR_OR_TAR --out DIR

The root holds plan.json and runs/<key>/{done.json,step_<n>.json.gz,spectrum_682.json.gz} of
ch_bridge. Runs that are not finished are listed and left out, and so are runs whose training
failed. At step 682 each of the three changed arms is read at the hidden displacement of the AdamW
run of its order and mirror, between two of its own length factors. The contrasts, the rule and
its words were committed before any run. CPU only, NumPy only.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from . import ch_followup as fu, ch_forms as forms, ch_forms_report as fr, ch_spectral_report as pr, ch_swap_report as sr

ALL = fr.ALL
NATIVE = "a_diag_a"
# AdamW's momentum without the division, Muon's momentum with it, Muon's momentum without it.
FLAT, MOM, BOTH = CHANGED = ("a_id_a", "m_diag_a", "m_id_a")
# (measure, sign of a deficit). The rule is registered on the first. The others are shown with the same rule.
MEASURES = sr.MEASURES
SHOWN = ("Seen", "Rebind", "neutral_C", forms.PRIMARY)
CONTRASTS = ("gate", "division", "momentum", "interaction", "division|adamw momentum", "division|muon momentum",
             "momentum|divided", "momentum|not divided")
# The two directional predictions of part H. The momentum has none.
PREDICTED = ("gate", "division")
WORDS = ("no gap in these runs", "division and momentum", "division", "momentum", "not attributed")
LOST = "not readable, an arm lost the fit at this displacement"
UNREAD = "not readable"
SEEN_FLOOR = 80.0
# Above this relative difference between the lengths a run took in sum and its factor times AdamW's, the report says so.
LENGTH_TOLERANCE = 1e-3
RANKS = ("stable_rank", "entropy_rank")


def tag(kappa):
    return f"{kappa:g}"


def collect(store):
    """Verified readouts of every finished run, the unfinished runs and the runs whose training failed."""
    plan = store.load("plan.json")
    nodes, records, pending, failed, reference = plan["nodes"], {}, [], [], None
    for key, exp in plan["jobs"].items():
        d = f"runs/{key}/"
        if not store.has(d + "done.json"):
            (failed if store.has(d + "diverged.json") else pending).append(key)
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
                if (row["arm"] != exp["arm"] or row["lr"] != plan["rate"] * plan["factor"][i]
                        or row["aux_lr"] != plan["aux_lr"] * plan["factor"][i]):
                    raise ValueError(f"Policy or rate differs from the plan at update {i + 1} of {key}")
            rows = packet["grid"]["rows"]
            if len(rows) != 2048 or any(x["h"] != 2 * exp["mirror"] - 1 for x in rows):
                raise ValueError("Grid of the other mirror " + key)
            table, reference = fr.family_table(packet, reference)
            out[node] = (table, packet["monitor"], packet["displacement"]["norm"])
        audit = [row["audit"] for row in last]
        own, taken = (float(sum(x[k] for x in audit)) for k in ("adamw_length", "applied_length"))
        steps = dict(adamw_path=own, path=taken, factor=taken / own if own > 0 else 0.,
                     cosine=float(np.mean([x["cosine"] for x in audit])),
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
    return plan, records, pending, failed


def choose(plan, pending):
    """Orders of the registered reading: all four once no run is pending, the core block before that.

    A run whose training failed is finished. It has no readout, and its cell is missing from its order.
    """
    every = sorted({(e["rotation"], e["seed"]) for e in plan["jobs"].values()})
    core = sorted({(e["rotation"], e["seed"]) for e in plan["jobs"].values() if e["block"] == "core"})
    missing = {(plan["jobs"][k]["rotation"], plan["jobs"][k]["seed"]) for k in pending}
    complete = [o for o in every if o not in missing]
    if not pending:
        return "four orders", complete
    if all(o in complete for o in core):
        return "core", core
    return "provisional", complete


def bracket(points, target):
    """The neighbouring length factors between whose displacements the target lies, with the factor at the target.

    ``points`` are (displacement, factor) of one arm in one order and mirror. Outside their range
    the result names the side: every run of the arm moved farther than the target, or less far.
    """
    points = sorted(points)
    if len(points) < 2:
        return "fewer than two factors"
    if target < points[0][0]:
        return "moved farther at every factor"
    if target > points[-1][0]:
        return "moved less far at every factor"
    for (da, ka), (db, kb) in zip(points, points[1:]):
        if da <= target <= db:
            w = 0. if db == da else (math.log(target) - math.log(da)) / (math.log(db) - math.log(da))
            return ka, kb, math.exp(math.log(ka) + w * (math.log(kb) - math.log(ka)))
    raise ValueError("Unordered displacements")


def analyze(records, last):
    """Cells over [order, family, measure] at the last step, the 2 x 2 at AdamW's displacement, and what was interpolated."""
    by = {}
    for r in records.values():
        e = r["exp"]
        by[e["arm"], e["kappa"], e["rotation"], e["seed"], e["mirror"]] = r["nodes"][last]
    orders = sorted({k[2:4] for k in by})
    kappas = sorted({k[1] for k in by if k[0] != NATIVE})

    def pair(fn, order):
        """Mean over the two mirrors of fn(mirror), or None when either mirror has no value."""
        got = [fn(order, m) for m in (0, 1)]
        return None if any(g is None for g in got) else (got[0] + got[1]) / 2

    def stack(fn):
        """[order, family, measure] over the orders in which fn is defined, with those orders."""
        got = [(o, pair(fn, o)) for o in orders]
        keep = [o for o, v in got if v is not None]
        return (np.stack([v for _, v in got if v is not None]), keep) if keep else (None, [])

    def final(arm, kappa):
        return lambda o, m: by[(arm, kappa, *o, m)][0] if (arm, kappa, *o, m) in by else None

    def ladder(arm, o, m):
        """The points of one arm in one order and mirror: (displacement, family table, factor)."""
        return [(by[(arm, k, *o, m)][2], by[(arm, k, *o, m)][0], k) for k in kappas if (arm, k, *o, m) in by]

    def matched(arm):
        """The arm at the displacement of the AdamW run of the same order and mirror, between its own factors."""
        def fn(o, m):
            points = ladder(arm, o, m)
            if (NATIVE, 1.0, *o, m) not in by or len(points) < 2:
                return None
            return pr.at_displacement([(d, t) for d, t, _ in points], by[(NATIVE, 1.0, *o, m)][2])
        return fn

    def slopes(arm):
        def fn(o, m):
            points = ladder(arm, o, m)
            return pr.slope([(d, t) for d, t, _ in points]) if len(points) >= 3 else None
        return fn
    cells = {("final", NATIVE, 1.0): stack(final(NATIVE, 1.0))}
    for arm in CHANGED:
        for k in kappas:
            cells["final", arm, k] = stack(final(arm, k))
        cells["at_adamw", arm, None] = stack(matched(arm))
        cells["slope", arm, None] = stack(slopes(arm))

    def minus(x, y):
        (u, ou), (v, ov) = x, y
        keep = [o for o in ou if o in ov]
        if u is None or v is None or not keep:
            return None, []
        return u[[ou.index(o) for o in keep]] - v[[ov.index(o) for o in keep]], keep
    adamw = cells["final", NATIVE, 1.0]
    diffs = {}
    for arm in CHANGED:
        # Each arm on the orders in which it can be read, whatever the other arms do.
        diffs[f"at_adamw:{arm} - adamw"] = minus(cells["at_adamw", arm, None], adamw)
        diffs[f"slope:{arm}"] = cells["slope", arm, None]
        for k in kappas:
            diffs[f"final:{arm}@{tag(k)} - adamw"] = minus(cells["final", arm, k], adamw)
    # The 2 x 2 on the orders in which all four of its cells can be read.
    four = {NATIVE: adamw, **{arm: cells["at_adamw", arm, None] for arm in CHANGED}}
    keep = [o for o in orders if all(o in item[1] for item in four.values())]
    block = None
    if keep:
        x = {arm: item[0][[item[1].index(o) for o in keep]] for arm, item in four.items()}
        a, f, m, b = (x[k] for k in (NATIVE, FLAT, MOM, BOTH))
        block = dict(orders=keep, cells=x, diffs={
            "gate": b - a, "division": (f - a + b - m) / 2, "momentum": (m - a + b - f) / 2, "interaction": b - f - m + a,
            "division|adamw momentum": f - a, "division|muon momentum": b - m,
            "momentum|divided": m - a, "momentum|not divided": b - f})
    # What the interpolation used, and how far each arm moved at AdamW's own step lengths.
    inside, equal = {}, {}
    for arm in CHANGED:
        got = dict(runs=0, read=0, brackets={}, outside={}, factors=[])
        ratios = {}
        for o in orders:
            for m in (0, 1):
                if (NATIVE, 1.0, *o, m) not in by:
                    continue
                target = by[(NATIVE, 1.0, *o, m)][2]
                if (arm, 1.0, *o, m) in by:
                    ratios.setdefault(o, []).append(by[(arm, 1.0, *o, m)][2] / target)
                points = [(d, k) for d, _, k in ladder(arm, o, m)]
                if not points:
                    continue
                got["runs"] += 1
                hit = bracket(points, target)
                if isinstance(hit, str):
                    got["outside"][hit] = got["outside"].get(hit, 0) + 1
                else:
                    name = f"{tag(hit[0])}-{tag(hit[1])}"
                    got["brackets"][name] = got["brackets"].get(name, 0) + 1
                    got["factors"].append(hit[2])
                    got["read"] += 1
        factors = got.pop("factors")
        got["factor_at_adamw_displacement"] = float(np.exp(np.mean(np.log(factors)))) if factors else None
        inside[arm] = got
        per = {str(o[1]): float(np.mean(v)) for o, v in sorted(ratios.items())}
        equal[arm] = dict(by_order=per, mean=float(np.mean(list(per.values()))) if per else None)
    return orders, cells, diffs, block, inside, equal


def read(item, measure):
    x, keep = item
    return None if x is None else pr.interval(x[:, :, [ALL.index(measure)]], keep)


def rule(gate, division, momentum, sign):
    """The registered words for one measure. ``sign`` is the sign of a deficit on it."""
    if not sr.beyond(gate, sign):
        return WORDS[0]
    d, m = sr.beyond(division, sign), sr.beyond(momentum, sign)
    return WORDS[1] if d and m else WORDS[2] if d else WORDS[3] if m else WORDS[4]


def verdicts(block):
    """The registered reading of the 2 x 2 at AdamW's displacement."""
    if block is None:
        return dict(orders=[], seen=None, low_fit=[], measures={m: dict(verdict=UNREAD) for m, _ in MEASURES})
    keep = block["orders"]
    seen = {a: float(block["cells"][a][:, :, ALL.index("Seen")].mean()) for a in (NATIVE, *CHANGED)}
    low = [a for a, v in seen.items() if v < SEEN_FLOOR]
    out = dict(orders=[s for _, s in keep], seen=seen, low_fit=low, measures={},
               levels={a: {k: float(block["cells"][a][:, :, ALL.index(k)].mean()) for k in SHOWN} for a in seen})
    for measure, sign in MEASURES:
        r = {c: pr.interval(block["diffs"][c][:, :, [ALL.index(measure)]], keep) for c in CONTRASTS}
        gate = r["gate"]["mean"]
        out["measures"][measure] = dict(
            r, verdict=LOST if low else rule(r["gate"], r["division"], r["momentum"], sign),
            together=sr.together(r["interaction"], sign),
            predicted={c: fu.verdict(r[c]["mean"], r[c]["lo95"], r[c]["hi95"], sign) for c in PREDICTED},
            share_of_division=r["division"]["mean"] / gate if gate else None)
    return out


def low_fit(cells):
    """Cells that end with Seen under the floor. Their Rebind is not a reading at equal fit."""
    out = []
    for (reading, arm, kappa), item in cells.items():
        r = read(item, "Seen") if reading == "final" else None
        if r is not None and r["mean"] < SEEN_FLOOR:
            out.append(f"{arm}@{tag(kappa)}")
    return out


def lengths(records):
    """Per cell: how the lengths taken compare with the lengths due, and how straight the path was."""
    by = {}
    for r in records.values():
        e, s = r["exp"], r["steps"]
        moved = r["nodes"][max(r["nodes"])][2]
        row = dict(factor=s["factor"], cosine=s["cosine"], length_error=s["length_error"], displacement=moved,
                   factor_error=abs(s["factor"] / e["kappa"] - 1),
                   path=s["path"], straightness=moved / s["path"] if s["path"] > 0 else 0.)
        row.update({k: (r["shape"] or {}).get(k) for k in (*RANKS, "top_share")})
        by.setdefault((e["arm"], e["kappa"]), []).append(row)
    out = {}
    for (arm, kappa), rows in sorted(by.items()):
        # The error of one matrix at one update is rounding in FP32 and is shown. The sum over a run is what is checked.
        item = dict(runs=len(rows), length_error=max(x["length_error"] for x in rows),
                    factor_error=max(x["factor_error"] for x in rows))
        for k in ("factor", "cosine", "displacement", "path", "straightness", *RANKS, "top_share"):
            got = [x[k] for x in rows if x[k] is not None]
            item[k] = float(np.mean(got)) if got else None
        out[f"{arm}@{tag(kappa)}"] = item
    return out, [name for name, item in out.items() if item["factor_error"] > LENGTH_TOLERANCE]


def line(name, r):
    return f"   {name:26s} {r['mean']:+8.3f} [{r['lo95']:+.3f}, {r['hi95']:+.3f}] resampled over {r['resampled']}"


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
    core = [k for k in pending if plan["jobs"][k]["block"] == "core"]
    print(len(records), "runs read,", len(core), "core and", len(pending) - len(core), "extension runs pending,",
          len(failed), "with failed training", failed or "")
    if not records:
        return
    last = plan["nodes"][-1]
    basis, use = choose(plan, pending)
    kept = {k: r for k, r in records.items() if (r["exp"]["rotation"], r["exp"]["seed"]) in use}
    runs = []
    for key, r in sorted(records.items()):
        e = r["exp"]
        for step, (table, loss, moved) in sorted(r["nodes"].items()):
            runs.append([e["arm"], e["kappa"], e["rotation"], e["seed"], e["mirror"], e["block"], step, loss, moved,
                         *[float(table[:, ALL.index(k)].mean()) for k in SHOWN]])
    fu.write_csv(args.out / "runs.csv", ["arm", "factor", "rotation", "order", "mirror", "block", "step", "train_M",
                                         "displacement", *SHOWN], runs)
    orders, cells, diffs, block, inside, equal = analyze(kept, last) if kept else ([], {}, {}, None, {}, {})
    rows = []
    for (reading, arm, kappa), item in cells.items():
        for k in ALL:
            r = read(item, k)
            rows.append([reading, arm, "" if kappa is None else kappa, k,
                         *(["", "", "", "", "no order has both mirrors"] if r is None else
                           [r["mean"], r["lo95"], r["hi95"], " ".join(map(str, r["orders"])), r["resampled"]])])
    fu.write_csv(args.out / "cells.csv", ["reading", "arm", "factor", "measure", "mean", "lo95", "hi95", "orders",
                                          "resampled"], rows)
    rows = []
    for name, item in diffs.items():
        for k in ALL:
            r = read(item, k)
            if r is not None:
                rows.append([name, k, r["mean"], r["lo95"], r["hi95"], " ".join(map(str, r["orders"])), r["resampled"]])
    if block:
        for name in CONTRASTS:
            for k in ALL:
                r = pr.interval(block["diffs"][name][:, :, [ALL.index(k)]], block["orders"])
                rows.append(["2x2:" + name, k, r["mean"], r["lo95"], r["hi95"], " ".join(map(str, r["orders"])), r["resampled"]])
    fu.write_csv(args.out / "contrasts.csv", ["contrast", "measure", "mean", "lo95", "hi95", "orders", "resampled"], rows)
    taken, off = lengths(kept)
    fu.write_csv(args.out / "lengths.csv", ["cell", "runs", "factor_taken", "largest_factor_error",
                                            "largest_error_of_one_matrix_at_one_update", "cosine_with_adamw",
                                            "displacement", "path", "straightness", *RANKS, "top_share"],
                 [[name, v["runs"], v["factor"], v["factor_error"], v["length_error"], v["cosine"], v["displacement"],
                   v["path"], v["straightness"], *[v[k] for k in (*RANKS, "top_share")]] for name, v in taken.items()])
    reading = verdicts(block)
    result = dict(pending=pending, failed=failed, complete=not pending, basis=basis, orders=[s for _, s in use],
                  interpolation=inside, displacement_at_equal_step_length=equal, low_fit=low_fit(cells),
                  lengths=taken, lengths_off=off, reading=reading)
    fu.save_json(args.out / "readout.json", result)
    note = {"four orders": "", "core": "(core block: the extension is not finished)",
            "provisional": "(provisional: core runs pending)"}[basis]
    print("orders of this reading:", result["orders"], "; 2 x 2 read in", reading["orders"])
    for arm in CHANGED:
        v, e = inside.get(arm), equal.get(arm)
        if v:
            print(f" {arm}: read in {v['read']} of {v['runs']} order and mirror cells, between factors {v['brackets']}",
                  f"outside {v['outside']}" if v["outside"] else "", "; factor at AdamW's displacement",
                  None if v["factor_at_adamw_displacement"] is None else round(v["factor_at_adamw_displacement"], 3),
                  "; displacement at factor 1 over AdamW's", None if e["mean"] is None else round(e["mean"], 3))
    if result["low_fit"]:
        print("LOW FIT at step 682:", " ".join(result["low_fit"]))
    if off:
        print("SUMMED LENGTHS OFF by more than", LENGTH_TOLERANCE, "in", " ".join(off))
    if reading["seen"]:
        print("at AdamW's displacement:", {a: {k: round(v, 2) for k, v in level.items()} for a, level in reading["levels"].items()})
    for (measure, _), kind in zip(MEASURES, ("registered", "shown", "shown")):
        v = reading["measures"][measure]
        print(f"{measure} ({kind}) -> {v['verdict']} {note}")
        if "gate" not in v:
            continue
        print("   together:", v["together"], "; predictions:", ", ".join(f"{c} {w}" for c, w in v["predicted"].items()))
        for c in CONTRASTS:
            print(line(c, v[c]))


if __name__ == "__main__":
    main()
