"""Form of the first false line, read with the contrasts of the registered follow-up reports.

    python -m tools.order_followup.ch_forms_report scales --scale 520m=PATH --scale 1.2b=PATH \
        [--scale 130m=PATH] [--scale 300m=PATH] --out DIR
    python -m tools.order_followup.ch_forms_report dataswitch --root DIR_OR_TAR --out DIR
    python -m tools.order_followup.ch_forms_report spectral --root DIR_OR_TAR --out DIR

PATH and DIR_OR_TAR are the roots that the registered reports of parts A, B and C read. The
predictions and rules are in FOLLOWUP_20261230.md, part E, committed before any of these roots was
read for this measure. 130m and 300m are the widths on which the classes were defined. They are
labelled as discovery and never enter the pool.

The registered reports collect, verify and contrast the packets. This script only widens their
family tables by the columns of ch_forms. Every contrast is therefore the registered one on
another measure, and the columns of the registered measures reproduce the registered numbers.
CPU only.
"""
import argparse
import contextlib
from pathlib import Path

import numpy as np

from . import ch_followup as fu, ch_forms as forms

ALL = fu.KEYS + forms.KEYS
DISCOVERY = ("130m", "300m")
NEW = ("520m", "1.2b")
SHOWN = ("Rebind", *forms.SHOWN)
_registered_table = fu.family_table


def family_table(packet, reference=None):
    """The registered family table with the class shares of ch_forms appended."""
    table, signature = _registered_table(packet, reference)
    return np.concatenate([table, forms.table(packet)], axis=1), signature


@contextlib.contextmanager
def extended():
    """Let the registered collect, analyze and read functions carry the extra columns."""
    keep = fu.KEYS, fu.family_table
    fu.KEYS, fu.family_table = ALL, family_table
    try:
        yield
    finally:
        fu.KEYS, fu.family_table = keep


def read(x, measure):
    """Mean and 95% interval of one measure of an [order, family, measure] array of differences."""
    y = x[:, :, [ALL.index(measure)]]
    lo, hi = fu.intervals(y)[0]
    return dict(mean=float(y.mean()), lo95=float(lo), hi95=float(hi), by_order=[float(v) for v in y.mean((1, 2))])


def predicted(r, sign):
    """A reading with the words of a directional prediction. ``sign`` is +1 or -1."""
    return dict(r, predicted="positive" if sign > 0 else "negative",
                verdict=fu.verdict(r["mean"], r["lo95"], r["hi95"], sign))


def switch_rule(data, base, after, repair):
    """Part B's reading for a share that a deficit raises: the registered rule on its negative."""
    if not data["hi95"] < 0:
        return "not readable, the reassigned text did not lower this share in this set"
    if not base["lo95"] > 0:
        return "no first-half excess to remove in this set"
    if repair["hi95"] < 0:
        return "partly repaired" if after["lo95"] > 0 else "repaired"
    return "locked in" if after["lo95"] > 0 else "undetermined"


def spectral_rule(shape, middle, size):
    """Rules S and Z of part C for a share that a deficit raises: the registered rule on its negative."""
    if shape is None or size is None:
        return "not readable yet"
    s = shape["hi95"] < 0 and (middle is None or shape["mean"] <= middle["mean"] <= 0 or middle["hi95"] < 0)
    z = size["lo95"] > 0
    return ("spectral shape and step size both matter" if s and z else "spectral shape" if s
            else "step size" if z else "no ordered effect of either")


def line(name, r):
    return f"  {name:34s} {r['mean']:+8.3f} [{r['lo95']:+.3f}, {r['hi95']:+.3f}]" + (
        "  " + r["verdict"] if "verdict" in r else "")


def scales(args):
    """F1 on every width, and on the pool of the widths that were not used to define the classes."""
    from . import ch_scales_report as rep
    done, pending, orders = {}, {}, None
    with extended():
        for item in args.scale:
            name, _, path = item.partition("=")
            store = fu.Store(path)
            data, missing = rep.collect(store)
            store.close()
            if data is None:
                pending[name] = missing
                print(name, "is incomplete,", len(missing), "of 16 parents missing. Not read.")
                continue
            o, means, diffs = rep.contrasts(data)
            if orders not in (None, o):
                raise ValueError("Scales used different training orders")
            orders = o
            fu.write_csv(args.out / name / "means.csv", ["step", "path", "train_M", *ALL], means)
            fu.write_csv(args.out / name / "contrasts.csv", *fu.contrast_rows(diffs, ALL, o))
            done[name] = diffs
    new = [k for k in done if k not in DISCOVERY]
    scopes = dict(done)
    if new:
        scopes["pooled_new_scales"] = {c: np.mean([done[k][c] for k in new], axis=0) for c in done[new[0]]}
        fu.write_csv(args.out / "pooled_new_scales" / "contrasts.csv",
                     *fu.contrast_rows(scopes["pooled_new_scales"], ALL, orders))
    result = dict(pending=pending, discovery=[k for k in done if k in DISCOVERY], new=new,
                  complete=all(k in new for k in NEW), scopes={})
    for scope, diffs in scopes.items():
        block = dict(F1=predicted(read(diffs["first_682"], forms.PRIMARY), +1),
                     shown={c: {m: read(diffs[c], m) for m in SHOWN} for c in ("first_682", "second_682", "first_341")})
        result["scopes"][scope] = block
        print(scope, "(discovery)" if scope in DISCOVERY else "" if scope in new or result["complete"] else
              "(provisional, needs " + " and ".join(NEW) + ")")
        print(line("F1 first half, " + forms.PRIMARY, block["F1"]))
        for m in SHOWN:
            print(line("   first half, " + m, block["shown"]["first_682"][m]))
    fu.save_json(args.out / "readout.json", result)
    if not new:
        print("No width outside the discovery set is complete. F1 is not read.")


def dataswitch(args):
    """F2 on the original-text suffixes, and part B's reading of the class share in each family set."""
    from . import ch_dataswitch_report as rep
    store = fu.Store(args.root)
    with extended():
        plan, got, missing = rep.collect(store)
        store.close()
        if got is None:
            print("Incomplete:", len(missing), "of", len(plan["jobs"]), "prefixes are not finished. Nothing is read.")
            return
        data, families = got
        orders, means, diffs, index = rep.analyze(data, families, plan["treated"])
        registered = rep.verdicts(diffs, index)
    for group, ix in index.items():
        rows = [[step, first, second, text, *[float(v) for v in w], *[float(v) for v in x[:, ix].mean((0, 1))]]
                for step, first, second, text, w, x in means]
        fu.write_csv(args.out / f"means_{group}.csv",
                     ["step", "first", "second", "data", "train_M", *[f"train_M_{k}" for k in rep.MONITORS], *ALL], rows)
        fu.write_csv(args.out / f"contrasts_{group}.csv",
                     *fu.contrast_rows({k: v[:, ix] for k, v in diffs.items()}, ALL, orders))
    f2 = predicted(read(diffs["first|orig_682"], forms.PRIMARY), +1)
    reading = {}
    for group in ("treated", "untreated"):
        block = {}
        for m in forms.SHOWN[:3]:
            r = {name: read(diffs[c][:, index[group]], m)
                 for name, c in (("data", "data_682"), ("first|orig", "first|orig_682"),
                                 ("first|div", "first|div_682"), ("repair", "repair_682"))}
            block[m] = dict(r, verdict=switch_rule(r["data"], r["first|orig"], r["first|div"], r["repair"]))
        reading[group] = block
    result = dict(orders=[s for _, s in orders], families={g: [families[i] for i in ix] for g, ix in index.items()},
                  F2=f2, measure=forms.PRIMARY, reading=reading,
                  registered_measures={g: {m: v["verdict"] for m, v in b["measures"].items()} for g, b in registered.items()})
    fu.save_json(args.out / "readout.json", result)
    print("Original-text suffixes, all 16 families, four new orders")
    print(line("F2 first half, " + forms.PRIMARY, f2))
    for group, block in reading.items():
        print(group, "families")
        for m, v in block.items():
            print(f"  {m:14s}", *[f"{k} {v[k]['mean']:+.3f} [{v[k]['lo95']:+.3f}, {v[k]['hi95']:+.3f}]"
                                  for k in ("data", "first|orig", "first|div", "repair")], "->", v["verdict"],
                  "" if m == forms.PRIMARY else "(shown, not registered)")
    print("registered measures, recomputed here:", result["registered_measures"])


def spectral(args):
    """F3 on the native arms, and rules S and Z of part C on the class share."""
    from . import ch_spectral_report as rep
    store = fu.Store(args.root)
    with extended():
        plan, records, pending = rep.collect(store)
        store.close()
        core = [k for k in pending if plan["jobs"][k]["block"] == "core"]
        print(len(records), "runs read,", len(core), "core and", len(pending) - len(core), "extension runs pending")
        if not records:
            return
        orders, full, arms, by, cells, diffs = rep.analyze(records, plan["nodes"][-1])
        rows = []
        for (reading, a, lr), (x, keep) in cells.items():
            for k in ALL:
                r = None if x is None else rep.interval(x[:, :, [ALL.index(k)]], keep)
                rows.append([reading, a, "" if lr is None else lr, k,
                             *(["", "", "", "", "no order has both mirrors"] if r is None else
                               [r["mean"], r["lo95"], r["hi95"], " ".join(map(str, r["orders"])), r["resampled"]])])
        fu.write_csv(args.out / "cells.csv",
                     ["reading", "arm", "lr", "measure", "mean", "lo95", "hi95", "orders", "resampled"], rows)
        rows = []
        for name in diffs:
            for k in ALL:
                r = rep.read(diffs, name, k)
                if r is not None:
                    rows.append([name, k, r["mean"], r["lo95"], r["hi95"], " ".join(map(str, r["orders"])), r["resampled"]])
        fu.write_csv(args.out / "contrasts.csv", ["contrast", "measure", "mean", "lo95", "hi95", "orders", "resampled"], rows)
        reading = {}
        for m in forms.SHOWN[:3]:
            native = {name: rep.read(diffs, f"{name}:muon@0.001-adamw", m) for name in ("final", "equal_fit")}
            shape, middle, size = (rep.read(diffs, c, m) for c in
                                   ("at_adamw:p1-muon", "at_adamw:p05-muon", "slope:mean of muon, p05, p1"))
            reading[m] = dict(native=native, shape=shape, middle=middle, size=size,
                              verdict=spectral_rule(shape, middle, size))
        registered = rep.verdict(diffs)
    f3 = reading[forms.PRIMARY]["native"]["final"]
    f3 = None if f3 is None else predicted(f3, +1)
    result = dict(pending=pending, complete_core=not core, orders=[s for _, s in orders],
                  orders_with_every_arm=[s for _, s in full], F3=f3, measure=forms.PRIMARY, reading=reading,
                  registered_measures={m: v["verdict"] for m, v in registered.items()})
    fu.save_json(args.out / "readout.json", result)
    note = "" if result["complete_core"] else "(provisional, core runs pending)"
    if f3:
        print(line("F3 Muon 1e-3 minus AdamW, " + forms.PRIMARY, f3), note)
    for m, v in reading.items():
        print(m, "->", v["verdict"], note, "" if m == forms.PRIMARY else "(shown, not registered)")
        for name in ("shape", "middle", "size"):
            if v[name]:
                print(f"   {name:6s} {v[name]['mean']:+.3f} [{v[name]['lo95']:+.3f}, {v[name]['hi95']:+.3f}] resampled over",
                      v[name]["resampled"])
    print("registered measures, recomputed here:", result["registered_measures"])


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="layout", required=True)
    s = sub.add_parser("scales")
    s.add_argument("--scale", action="append", required=True, metavar="NAME=PATH")
    for name in ("dataswitch", "spectral"):
        sub.add_parser(name).add_argument("--root", required=True)
    for s in sub.choices.values():
        s.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    {"scales": scales, "dataswitch": dataswitch, "spectral": spectral}[args.layout](args)


if __name__ == "__main__":
    main()
