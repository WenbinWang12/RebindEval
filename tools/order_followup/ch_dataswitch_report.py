"""Pre-specified reading of the second-half data switch. See FOLLOWUP_20261229.md, part B.

    python -m tools.order_followup.ch_dataswitch_report --root DIR_OR_TAR --out DIR

The root holds plan.json and runs/<key>/{done.json,<label>.json.gz} of ch_dataswitch. The
contrasts, the two gates and the wording of the verdict were committed before any run. CPU only.
"""
import argparse
from pathlib import Path

import numpy as np

from . import ch_followup as fu

HALF = 341
OPT = {"adamw": "A", "muon": "M"}
DATA = ("orig", "div")
SETS = ("untreated", "treated", "all")
PRIMARY = ("neutral_C", "Rebind")
MONITORS = ("treated", "untreated", "reassigned")
# Part A's predictions, read here on the original-data suffixes of four new orders.
REPLICATION = (("P1", "first|orig_682", "neutral_C", -1), ("P2", "first|orig_682", "Rebind", -1),
               ("P3", "AM-MA|orig_682", "Rebind", +1), ("P4", "AM-MA|orig_682", "neutral_C", +1),
               ("P5", "MA-AA|orig_682", "Rebind", -1))


def collect(store):
    """Verified family tables keyed by (step, first, second, data, rotation, seed, mirror)."""
    plan = store.load("plan.json")
    schedule, jobs = plan["schedule"], plan["jobs"]
    missing = [k for k in jobs if not store.has(f"runs/{k}/done.json")]
    if missing:
        return plan, None, missing
    labels = ["fork"] + [f"{b}_{t}" for b in plan["branches"] for t in (405, 682)]
    data, reference = {}, None
    for key, exp in jobs.items():
        d = f"runs/{key}/"
        done = store.load(d + "done.json")
        meta = done["meta"]
        if meta["experiment"] != exp or meta["key"] != key or meta["plan"] != fu.digest(plan):
            raise ValueError("Receipt of another plan: " + key)
        r, s, m, a = (exp[k] for k in ("rotation", "seed", "mirror", "arm"))
        identity = fu.digest([fu.digest(plan), key, False])
        history = {}
        for label in labels:
            b, stream, step = (a, "orig", HALF) if label == "fork" else (*label.split("_")[:2], int(label[-3:]))
            packet = store.load(d + label + ".json.gz")
            fu.check_packet(packet, identity, label, step)
            log, summary = packet["metrics"], done["result"][label]
            if packet["monitor"] != summary["monitor"] or packet["monitors"] != summary["monitors"]:
                raise ValueError("Receipt disagrees with endpoint " + key + " " + label)
            if label != "fork" and (log[:HALF] != history["fork"] or
                                    (step == 682 and log[:405] != history[label[:-3] + "405"])):
                raise ValueError("Suffix does not continue its own prefix " + key + " " + label)
            history[label] = log
            for i, row in enumerate(log):
                opt, text = (a, "orig") if i < HALF else (b, stream)
                if (row["arm"] != opt or row["data"] != text or row["lr"] != schedule[opt][i]
                        or row["aux_lr"] != schedule["aux"][i]):
                    raise ValueError(f"Policy, text or rate differs from the plan at update {i + 1} of {key} {label}")
            rows = packet["grid"]["rows"]
            if len(rows) != 2048 or any(x["h"] != 2 * m - 1 for x in rows):
                raise ValueError("Grid of the other mirror " + key)
            table, reference = fu.family_table(packet, reference)
            families = fu.family_ids(packet)
            name = (step, OPT[a], "" if label == "fork" else OPT[b], "" if label == "fork" else stream, r, s, m)
            data[name] = (table, [packet["monitor"], *[packet["monitors"][k] for k in MONITORS]])
    if len(data) != len(labels) * len(jobs):
        raise ValueError("Duplicate endpoints")
    return plan, (data, families), []


def analyze(data, families, treated):
    """Cell means and the registered contrasts as arrays over [order, family, measure]."""
    orders = sorted({k[4:6] for k in data})
    if [r for r, _ in orders] != [0, 0, 2, 2]:
        raise ValueError("Expected two orders in each rotation stratum")
    cells, means = {}, []
    for step, first, second, text in sorted({k[:4] for k in data}):
        got = [data[step, first, second, text, r, s, m] for r, s in orders for m in (0, 1)]
        x = np.array([v for v, _ in got]).reshape(len(orders), 2, len(families), len(fu.KEYS)).mean(1)
        cells[step, first, second, text] = x
        means.append((step, first, second, text, np.mean([w for _, w in got], axis=0), x))
    diffs = {"first_341": cells[341, "M", "", ""] - cells[341, "A", "", ""]}
    for t in (405, 682):
        c = {(f, s, d): cells[t, f, s, d] for f in "AM" for s in "AM" for d in DATA}
        for d in DATA:
            aa, am, ma, mm = (c[f, s, d] for f, s in (("A", "A"), ("A", "M"), ("M", "A"), ("M", "M")))
            for name, delta in (("first", (ma + mm - aa - am) / 2), ("second", (am + mm - aa - ma) / 2),
                                ("MA-AA", ma - aa), ("MM-AM", mm - am), ("AM-MA", am - ma),
                                ("interaction", mm - ma - am + aa)):
                diffs[f"{name}|{d}_{t}"] = delta
        for f in "AM":
            diffs[f"data|{f}-first_{t}"] = (c[f, "A", "div"] + c[f, "M", "div"] - c[f, "A", "orig"] - c[f, "M", "orig"]) / 2
        diffs[f"data_{t}"] = (diffs[f"data|A-first_{t}"] + diffs[f"data|M-first_{t}"]) / 2
        diffs[f"repair_{t}"] = diffs[f"first|div_{t}"] - diffs[f"first|orig_{t}"]
        diffs[f"repair|AdamW-suffix_{t}"] = diffs[f"MA-AA|div_{t}"] - diffs[f"MA-AA|orig_{t}"]
        diffs[f"repair|Muon-suffix_{t}"] = diffs[f"MM-AM|div_{t}"] - diffs[f"MM-AM|orig_{t}"]
    index = {"treated": [i for i, f in enumerate(families) if f in treated],
             "untreated": [i for i, f in enumerate(families) if f not in treated],
             "all": list(range(len(families)))}
    if len(index["treated"]) != len(treated) or not index["untreated"]:
        raise ValueError("Treated families do not match the scored families")
    return orders, means, diffs, index


def read(diffs, index, group, contrast, measure):
    x = diffs[contrast][:, index[group]][:, :, [fu.KEYS.index(measure)]]
    lo, hi = fu.intervals(x)[0]
    return dict(mean=float(x.mean()), lo95=float(lo), hi95=float(hi), by_order=[float(v) for v in x.mean((1, 2))])


def verdicts(diffs, index):
    """The registered reading at step 682, per family set and primary measure."""
    out = {}
    for group in ("treated", "untreated"):
        gate = {m: read(diffs, index, group, "data_682", m) for m in PRIMARY}
        opened = any(g["lo95"] > 0 for g in gate.values())
        block = dict(gate=gate, gate_open=opened, measures={})
        for m in PRIMARY:
            base, after, repair = (read(diffs, index, group, c, m) for c in ("first|orig_682", "first|div_682", "repair_682"))
            if not opened:
                word = "not readable, the reassigned text did not move this set"
            elif not base["hi95"] < 0:
                word = "no first-half deficit to repair in this set"
            elif repair["lo95"] > 0 and not after["hi95"] < 0:
                word = "repaired"
            elif repair["lo95"] > 0:
                word = "partly repaired"
            elif after["hi95"] < 0:
                word = "locked in"
            else:
                word = "undetermined"
            block["measures"][m] = {"first|orig": base, "first|div": after, "repair": repair, "verdict": word}
        out[group] = block
    return out


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    store = fu.Store(args.root)
    plan, got, missing = collect(store)
    store.close()
    if got is None:
        print("Incomplete:", len(missing), "of", len(plan["jobs"]), "prefixes are not finished. Nothing is read.")
        return
    data, families = got
    orders, means, diffs, index = analyze(data, families, plan["treated"])
    for group in SETS:
        ix = index[group]
        rows = [[step, first, second, text, *[float(v) for v in w], *[float(v) for v in x[:, ix].mean((0, 1))]]
                for step, first, second, text, w, x in means]
        fu.write_csv(args.out / f"means_{group}.csv",
                     ["step", "first", "second", "data", "train_M", *[f"train_M_{k}" for k in MONITORS], *fu.KEYS], rows)
        fu.write_csv(args.out / f"contrasts_{group}.csv",
                     *fu.contrast_rows({k: v[:, ix] for k, v in diffs.items()}, fu.KEYS, orders))
    replication = {}
    for name, contrast, measure, sign in REPLICATION:
        r = read(diffs, index, "all", contrast, measure)
        replication[name] = dict(r, contrast=contrast, measure=measure, predicted="positive" if sign > 0 else "negative",
                                 verdict=fu.verdict(r["mean"], r["lo95"], r["hi95"], sign))
    result = dict(orders=[s for _, s in orders], families={g: [families[i] for i in ix] for g, ix in index.items()},
                  replication=replication, reading=verdicts(diffs, index))
    fu.save_json(args.out / "readout.json", result)
    print("Original-data suffixes, all 16 families, four new orders")
    for name, r in replication.items():
        print(f"  {name} {r['contrast']:16s} {r['measure']:10s} {r['mean']:+8.3f} [{r['lo95']:+.3f}, {r['hi95']:+.3f}]  {r['verdict']}")
    for group, block in result["reading"].items():
        print(group, "families: gate", "open" if block["gate_open"] else "closed",
              {m: [round(g[k], 3) for k in ("mean", "lo95", "hi95")] for m, g in block["gate"].items()})
        for m, v in block["measures"].items():
            print(f"  {m:10s}", *[f"{k} {v[k]['mean']:+.3f} [{v[k]['lo95']:+.3f}, {v[k]['hi95']:+.3f}]"
                                 for k in ("first|orig", "first|div", "repair")], "->", v["verdict"])


if __name__ == "__main__":
    main()
