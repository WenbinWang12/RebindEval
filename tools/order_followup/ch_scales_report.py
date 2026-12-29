"""Pre-specified reading of the width replication of the 341+341 optimizer crossover.

    python -m tools.order_followup.ch_scales_report --scale 130m=PATH --scale 520m=PATH \
        --scale 1.2b=PATH [--scale 300m=PATH] --out DIR

PATH is the output directory of one scale, or a tar of it, holding plan.json and
runs/<key>/{done.json,fork.json.gz,adamw_405.json.gz,adamw_682.json.gz,muon_405.json.gz,
muon_682.json.gz}. The predictions and the decision rule below were committed before any of the
three new scales was read. See FOLLOWUP_20261229.md, part A. CPU only.
"""
import argparse
from pathlib import Path

import numpy as np

from . import ch_followup as fu

LABELS = ("fork", "adamw_405", "adamw_682", "muon_405", "muon_682")
PATHS = ("AA", "AM", "MA", "MM")
DISCOVERY = "300m"
SEEN_FLOOR = 80.0
# (name, contrast, measure, predicted sign). Fixed from the 300M reading of 2026-12-29.
PREDICTIONS = (
    ("P1", "first_682", "neutral_C", -1),
    ("P2", "first_682", "Rebind", -1),
    ("P3", "AM-MA_682", "Rebind", +1),
    ("P4", "AM-MA_682", "neutral_C", +1),
    ("P5", "MA-AA_682", "Rebind", -1),
)
PRIMARY = ("P1", "P2")


def collect(store):
    """Verified family tables of one scale, or the keys that are not finished."""
    plan = store.load("plan.json")
    schedule, jobs = plan["schedule"], plan["jobs"]
    missing = [k for k in jobs if not store.has(f"runs/{k}/done.json")]
    if missing:
        return None, missing
    data, reference = {}, None
    for key, exp in jobs.items():
        d = f"runs/{key}/"
        done = store.load(d + "done.json")
        meta = done["meta"]
        if meta["experiment"] != exp or meta["key"] != key or meta["plan"] != fu.digest(plan):
            raise ValueError("Receipt of another plan: " + key)
        r, s, m, a = (exp[k] for k in ("rotation", "seed", "mirror", "arm"))
        identity = fu.digest([fu.digest(plan), key])
        history = {}
        for label in LABELS:
            b, step = ("", 341) if label == "fork" else (label.split("_")[0], int(label[-3:]))
            packet = store.load(d + label + ".json.gz")
            fu.check_packet(packet, identity, label, step)
            log, summary = packet["metrics"], done["result"][label]
            if packet["monitor"] != summary["monitor"] or summary["step"] != step:
                raise ValueError("Receipt disagrees with endpoint " + key + " " + label)
            if (b and log[:341] != history["fork"]) or (step == 682 and log[:405] != history[b + "_405"]):
                raise ValueError("Suffix does not continue its own prefix " + key + " " + label)
            history[label] = log
            for i, row in enumerate(log):
                opt = a if i < 341 else b
                if row["arm"] != opt or row["lr"] != schedule[opt][i] or row["aux_lr"] != schedule["aux"][i]:
                    raise ValueError(f"Policy or rate differs from the plan at update {i + 1} of {key} {label}")
            rows = packet["grid"]["rows"]
            if len(rows) != 2048 or any(x["h"] != 2 * m - 1 for x in rows):
                raise ValueError("Grid of the other mirror " + key)
            table, reference = fu.family_table(packet, reference)
            data[step, (a[:1] + b[:1]).upper(), r, s, m] = (table, packet["monitor"])
    if len(data) != 5 * len(jobs):
        raise ValueError("Duplicate endpoints")
    return data, []


def contrasts(data):
    """Path means and paired differences as arrays over [order, family, measure]."""
    orders = sorted({(r, s) for _, _, r, s, _ in data})
    if [r for r, _ in orders] != [0, 0, 2, 2]:
        raise ValueError("Expected two orders in each rotation stratum")
    cells, means = {}, []
    for t, p in sorted({k[:2] for k in data}):
        rows = [data[t, p, r, s, m] for r, s in orders for m in (0, 1)]
        x = np.array([v for v, _ in rows]).reshape(len(orders), 2, 16, len(fu.KEYS)).mean(1)
        cells[t, p] = x
        means.append([t, p, float(np.mean([loss for _, loss in rows])), *[float(v) for v in x.mean((0, 1))]])
    diffs = {"first_341": cells[341, "M"] - cells[341, "A"]}
    for t in (405, 682):
        aa, am, ma, mm = (cells[t, p] for p in PATHS)
        for name, delta in (("AM-MA", am - ma), ("MM-AA", mm - aa), ("MA-AA", ma - aa), ("MM-AM", mm - am),
                            ("AM-AA", am - aa), ("MM-MA", mm - ma), ("first", (ma + mm - aa - am) / 2),
                            ("second", (am + mm - aa - ma) / 2), ("interaction", mm - ma - am + aa)):
            diffs[f"{name}_{t}"] = delta
    diffs["first_682_minus_341"] = diffs["first_682"] - diffs["first_341"]
    return orders, means, diffs


def read_predictions(diffs):
    """Mean, interval and verdict of every registered prediction."""
    x = np.concatenate([diffs[c][:, :, [fu.KEYS.index(k)]] for _, c, k, _ in PREDICTIONS], axis=2)
    ci = fu.intervals(x)
    out = {}
    for j, (name, contrast, measure, sign) in enumerate(PREDICTIONS):
        mean, (lo, hi) = float(x[:, :, j].mean()), ci[j]
        out[name] = dict(contrast=contrast, measure=measure, predicted="positive" if sign > 0 else "negative",
                         mean=mean, lo95=float(lo), hi95=float(hi), verdict=fu.verdict(mean, lo, hi, sign),
                         by_order=[float(v) for v in x[:, :, j].mean(1)])
    return out


def overall(pooled, per_scale):
    """The registered rule. ``pooled`` and ``per_scale`` hold read_predictions results of new scales."""
    words = [pooled[p]["verdict"] for p in PRIMARY]
    against = [s for s, r in per_scale.items() if any(r[p]["verdict"] == fu.VERDICTS[3] for p in PRIMARY)]
    if all(w == fu.VERDICTS[0] for w in words) and not against:
        return "replicated"
    if any(w in fu.VERDICTS[2:] for w in words):
        return "not replicated"
    return "partial"


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scale", action="append", required=True, metavar="NAME=PATH")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    done, pending, fit_rows, pred_rows = {}, {}, [], []
    orders = None
    for item in args.scale:
        name, _, path = item.partition("=")
        store = fu.Store(path)
        data, missing = collect(store)
        store.close()
        if data is None:
            pending[name] = missing
            print(name, "is incomplete,", len(missing), "of 16 parents missing. Not read.")
            continue
        o, means, diffs = contrasts(data)
        if orders not in (None, o):
            raise ValueError("Scales used different training orders")
        orders = o
        fu.write_csv(args.out / name / "means.csv", ["step", "path", "train_M", *fu.KEYS], means)
        fu.write_csv(args.out / name / "contrasts.csv", *fu.contrast_rows(diffs, fu.KEYS, o))
        seen = {r[1]: r[3 + fu.KEYS.index("Seen")] for r in means if r[0] == 682}
        low = min(seen.values()) < SEEN_FLOOR
        for r in means:
            fit_rows.append([name, r[0], r[1], r[2], r[3 + fu.KEYS.index("Seen")], r[3 + fu.KEYS.index("Rebind")]])
        done[name] = dict(diffs=diffs, predictions=read_predictions(diffs), low_fit=low, seen_682=seen)
    new = {k: v for k, v in done.items() if k != DISCOVERY}
    result = dict(pending=pending, scales={k: dict(low_fit=v["low_fit"], seen_682=v["seen_682"],
                                                    predictions=v["predictions"]) for k, v in done.items()})
    groups = {"pooled_new_scales": list(new)}
    if any(v["low_fit"] for v in new.values()) and not all(v["low_fit"] for v in new.values()):
        groups["pooled_new_scales_fit_ok"] = [k for k, v in new.items() if not v["low_fit"]]
    for label, members in groups.items():
        if not members:
            continue
        mean = {c: np.mean([new[k]["diffs"][c] for k in members], axis=0) for c in new[members[0]]["diffs"]}
        fu.write_csv(args.out / label / "contrasts.csv", *fu.contrast_rows(mean, fu.KEYS, orders))
        result[label] = dict(scales=members, predictions=read_predictions(mean))
    if new:
        result["complete"] = not pending
        result["overall"] = overall(result["pooled_new_scales"]["predictions"],
                                    {k: v["predictions"] for k, v in new.items()})
        # P3 is the main comparison named in the notes of the width runs. Say whether it agrees with the rule.
        p3 = result["pooled_new_scales"]["predictions"]["P3"]["verdict"]
        result["P3_pooled"] = p3
        result["P3_agrees_with_rule"] = (p3 == fu.VERDICTS[0]) == (result["overall"] == "replicated")
    for label in (*done, *groups):
        block = result["scales"][label] if label in done else result.get(label)
        if not block:
            continue
        for name, r in block["predictions"].items():
            pred_rows.append([label, name, r["contrast"], r["measure"], r["predicted"], r["mean"], r["lo95"],
                              r["hi95"], r["verdict"], *r["by_order"]])
    header = ["scope", "prediction", "contrast", "measure", "predicted", "mean", "lo95", "hi95", "verdict"]
    fu.write_csv(args.out / "predictions.csv", header + [str(s) for _, s in orders or []], pred_rows)
    fu.write_csv(args.out / "fit.csv", ["scale", "step", "path", "train_M", "Seen", "Rebind"], fit_rows)
    fu.save_json(args.out / "readout.json", result)
    for row in pred_rows:
        print(f"{row[0]:26s} {row[1]} {row[2]:10s} {row[3]:10s} {row[5]:+8.3f} [{row[6]:+.3f}, {row[7]:+.3f}]  {row[8]}")
    for name, v in done.items():
        print(name, "Seen at 682 by path", {k: round(x, 1) for k, x in v["seen_682"].items()},
              "LOW FIT" if v["low_fit"] else "")
    print("overall:", result.get("overall", "no new scale is complete"),
          "" if result.get("complete", False) else "(provisional, some scales are incomplete)")
    if "overall" in result:
        print("P3, AM minus MA on Rebind, in the pool:", result["P3_pooled"] + ".",
              "This agrees with the rule." if result["P3_agrees_with_rule"] else "This DISAGREES with the rule.")


if __name__ == "__main__":
    main()
