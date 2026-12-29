"""Spectral exponent sensitivity of early-name scores and free-decoding interventions.

Use the existing training-loss crossing weights. Interpolate measured outcomes
within family, never checkpoints, candidate probabilities or decoded strings.
"""
from collections import defaultdict
import csv
import math
from pathlib import Path

from . import probes, rescue_decode, run, stats, summarize

END = 682
CONDITIONS = ("seen", "all", "novel")
LURES = ("lure_old", "lure_control")
SUPPORT = (1207, 256, 16)


def _readouts(fit_path):
    with Path(fit_path).open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    groups = defaultdict(dict)
    nodes, skipped = {}, []
    for r in rows:
        arm, lr, p = r["arm"], float(r["lr"]), float(r["p"])
        block = arm.rsplit("_p", 1)[0]
        if ("endpoint", arm) in nodes or p in groups[lr, block]:
            raise ValueError(f"Repeated training arm {arm}")
        groups[lr, block][p] = arm
        nodes["endpoint", arm] = (END, END, 0.)
        if r["status"] == "not reached":
            skipped.append(arm)
            continue
        if r["status"] != "crossed":
            raise ValueError(f"Unknown equal-fit status for {arm}")
        a, b = int(r["left_step"]), int(r["right_step"])
        x, y, t = float(r["left_nll"]), float(r["right_nll"]), float(r["fraction"])
        if (not 0 <= a < b <= END or not 0 <= t <= 1 or not x >= .01 >= y > 0
                or not math.isclose((1-t)*math.log(x) + t*math.log(y), math.log(.01), abs_tol=1e-9)):
            raise ValueError(f"Inconsistent crossing for {arm}")
        nodes["equal_fit", arm] = (a, b, t)
    if not groups or any(set(arms) != {0., .5, 1.} for arms in groups.values()):
        raise ValueError("Need all three spectral powers in each training block")
    return groups, nodes, skipped


def _panel(sites):
    pairs = defaultdict(dict)
    for s in sites:
        key = s["family_id"], s["parent_id"], s["position"]
        tag, t = s["variant"], s["changed_slot"]
        if (tag not in LURES or tag in pairs[key] or not s["lure_class"].startswith("early")
                or s["classes"][t] != s["lure_class"] or (t in s["trained_here"]) != (tag == "lure_old")):
            raise ValueError(f"Unexpected lure site {s['id']}")
        pairs[key][tag] = s
    parents = {(f, p) for f, p, _ in pairs}
    if ((len(pairs), len(parents), len({f for f, _ in parents})) != SUPPORT
            or len({s["id"] for s in sites}) != len(sites)):
        raise ValueError("Changed early-lure panel")
    for k, pair in pairs.items():
        if set(pair) != set(LURES):
            raise ValueError(f"Missing lure counterpart {k}")
        old, ctrl = (pair[tag] for tag in LURES)
        t = old["changed_slot"]
        if (any(old[x] != ctrl[x] for x in ("changed_slot", "classes", "frequency"))
                or [j for j, (x, y) in enumerate(zip(old["names"], ctrl["names"], strict=True)) if x != y] != [t]):
            raise ValueError(f"Unmatched early competitor {k}")
    return parents


def _outcomes(packet, sites, parents):
    """Each key maps to a family vector. All subtractions retain identical support."""
    out, scores = {}, defaultdict(list)
    for site, result in zip(sites, packet["choice"], strict=True):
        if result["id"] != site["id"]:
            raise ValueError("Misaligned choice predictions")
        values = summarize.name_metrics(site, result)
        for metric in ("lure_log_odds", "lure_top"):
            scores[site["variant"], metric].append((site["family_id"], site["parent_id"], values[metric]))
    for metric in ("lure_log_odds", "lure_top"):
        for tag in LURES:
            out["choice", "early", tag, metric] = stats.reduce_families(scores[tag, metric])
        out["choice", "early", "old_minus_control", metric] = stats.diff(
            *(out["choice", "early", tag, metric] for tag in LURES))

    if set(packet["modes"]) != set(rescue_decode.MODES):
        raise ValueError("Incomplete decoding modes")
    expected = {(c, f, p) for c in CONDITIONS for f, p in parents}
    raw = {}
    for mode in rescue_decode.MODES:
        rows = packet["modes"][mode]
        data = {(r["condition"], r["family_id"], r["parent_id"]): r for r in rows}
        if data.keys() != expected or len(rows) != len(expected):
            raise ValueError(f"Unpaired generation rows in {mode}")
        if mode == "greedy":
            baseline = data
        if mode == "replay" and any(r[k] != baseline[idx][k] for idx, r in data.items()
                                    for k in ("generated_text", "valid", "answer")):
            raise ValueError("Replay differs from greedy")
        for metric in ("valid", "answer"):
            for c in CONDITIONS:
                raw[mode, c, metric] = stats.reduce_families(
                    (f, p, 100. * data[c, f, p][metric]) for f, p in parents)
    for (mode, c, metric), fs in raw.items():
        out[mode, c, "rate", metric] = fs
        if mode != "greedy":
            out[mode, c, "change_vs_greedy", metric] = stats.diff(fs, raw["greedy", c, metric])
        if c != "seen":
            gap = stats.diff(fs, raw[mode, "seen", metric])
            out[mode, c, "gap_vs_seen", metric] = gap
            for ref in ("greedy", "sham"):
                if mode != ref and mode != "greedy":
                    old = stats.diff(raw[ref, c, metric], raw[ref, "seen", metric])
                    out[mode, c, "rescue_vs_" + ref, metric] = stats.diff(gap, old)
    return out


def _interpolate(left, right, t):
    return {key: {f: (1-t)*value + t*right[key][f] for f, value in fs.items()}
            for key, fs in left.items()}


def _rows(table, **meta):
    for (mode, condition, quantity, metric), fs in table.items():
        lo, hi = stats.ci(fs)
        unit = "nats" if metric == "lure_log_odds" else "percent" if (
            quantity in (*LURES, "rate") and "arm" in meta) else "pp"
        yield dict(**meta, mode=mode, condition=condition, quantity=quantity, metric=metric,
                   unit=unit, families=len(fs), mean=math.fsum(fs.values())/len(fs), lo95=lo, hi95=hi)


def report(outputs, sites, fit_path, out):
    """P=1 minus p=0 at fixed LR, with paired bootstrap over families only."""
    groups, nodes, skipped = _readouts(fit_path)
    required = {(arm, step) for (_, arm), (a, b, _) in nodes.items() for step in (a, b)}
    if set(outputs) != required:
        raise ValueError(f"Spectral nodes missing {required - set(outputs)}, extra {set(outputs) - required}")
    parents = _panel(sites)
    raw = {k: _outcomes(packet, sites, parents) for k, packet in outputs.items()}
    per_arm, differences, missing, pooled = [], [], [], defaultdict(list)
    for (lr, block), arms in groups.items():
        for readout in ("endpoint", "equal_fit"):
            values = {}
            for p, arm in sorted(arms.items()):
                if (readout, arm) not in nodes:
                    continue
                a, b, t = nodes[readout, arm]
                values[p] = _interpolate(raw[arm, a], raw[arm, b], t)
                per_arm.extend(_rows(values[p], readout=readout, lr=lr, block=block, arm=arm,
                                     p=p, left_step=a, right_step=b, fraction=t))
            if 0. not in values or 1. not in values:
                missing.append(dict(readout=readout, lr=lr, block=block,
                                    missing_arms=[arms[p] for p in (0., 1.) if p not in values]))
                continue
            delta = {k: stats.diff(values[1.][k], values[0.][k]) for k in values[1.]}
            differences.extend(_rows(delta, readout=readout, lr=lr, block=block, contrast="p1_minus_p0"))
            pooled[readout, lr].append(delta)
    for (readout, lr), tables in pooled.items():
        if len(tables) < 2 or len(tables) < sum(rate == lr for rate, _ in groups):
            continue
        delta = {k: stats.average([x[k] for x in tables]) for k in tables[0]}
        differences.extend(_rows(delta, readout=readout, lr=lr, block="fixed_rotations_mean",
                                 contrast="p1_minus_p0"))

    summary = dict(nodes=len(outputs), draws=stats.DRAWS, seed=stats.SEED, early_pairs=SUPPORT[0],
                   parents=len(parents), families=SUPPORT[2], fit_sha256=probes.sha(fit_path),
                   not_reached=skipped, unavailable_contrasts=missing,
                   weighting="sites within parent, parents within family, equal families, fixed rotations",
                   equal_fit="Original first crossing of gold M NLL 0.01. Linear interpolation of readouts only.",
                   rescue="(condition minus seen) for mode minus that gap for greedy or sham",
                   contrast="p=1 minus p=0 within learning rate, opposite sign to original low-minus-high tables",
                   caveat="Ladder all is a separate set of prompts from the original G2. Intervals resample families only.",
                   contrasts=differences)
    out = Path(out)
    stats.save_csv(out / "per_arm.csv", per_arm)
    stats.save_csv(out / "contrasts.csv", differences)
    run.save(out / "summary.json", summary)
    return summary
