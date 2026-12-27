"""Compute paired family intervals for the eight mixed-role training runs."""
from collections import defaultdict
import gzip
import json

import numpy as np

from . import mixed_data, order, probes
from .mixed import GROUP, JOBS, LR, digest, save

DRAWS = 20_000
SEED = 20261227
METRICS = ("valid", "in_order", "first_early", "first_ready", "first_unknown", "empty")


def paired(cells):
    """cells[block,mirror,optimizer][arm] -> family x metric array of percentages."""
    values = {}
    for b in probes.SCHEDULES:
        for m in range(2):
            for a in LR:
                x = cells[b, m, a]
                fixed = x["swap_fixed"] - x["seen_fixed"]
                rotating = x["swap_rotating"] - x["seen_rotating"]
                values[b, m, a] = np.stack([fixed, rotating, fixed - rotating])
    series = {}
    for label, select in [("all", list(probes.SCHEDULES)), *((b, [b]) for b in probes.SCHEDULES)]:
        avg = {a: np.mean([values[b, m, a] for b in select for m in (0, 1)], axis=0) for a in LR}
        avg["muon_minus_adamw"] = avg["muon"] - avg["adamw"]
        for arm, x in avg.items():
            for j, contrast in enumerate(("fixed", "rotating", "fixed_minus_rotating")):
                series[label, arm, contrast] = x[j]
    return series


def intervals(cells, drop=None):
    # Each family has 16 paired parents. Resample the same 16 family indices for
    # both optimizers, both name assignments, every arm and both schedules.
    selected = [i for i in range(16) if i != drop]
    n = len(selected)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), DRAWS) / n
    out = {}
    for key, x in paired(cells).items():
        if x.shape != (16, len(METRICS)) or not np.isfinite(x).all():
            raise ValueError("Expected 16 complete family means")
        x = x[selected]
        lo, hi = np.quantile(weights @ x, [.025, .975], axis=0)
        out["/".join(key)] = {metric: dict(pp=float(x[:, j].mean()), ci95=[float(lo[j]), float(hi[j])])
                              for j, metric in enumerate(METRICS)}
    return out


def score(test, predictions):
    summaries = defaultdict(list)
    parents = defaultdict(set)
    for r, q in zip(test, predictions, strict=True):
        if (any(r[k] != q[k] for k in ("id", "parent_id", "family_id"))
                or q["valid"] != order.valid(r, q["generated_text"])):
            raise ValueError(f"Wrong order or validity for {r['id']}")
        w = order.walk(r, q["generated_text"])
        key = r["panel"], r["arm"], r["family_id"]
        summaries[key].append([q["valid"], w["dep"], w["first"] == "early",
                               w["first"] == "ready", w["first"] == "unknown", not w["lines"]])
        parents[key].add(r["parent_id"])
    matched = {}
    for arm in mixed_data.MATCHED_ARMS:
        rows = []
        for i in range(16):
            k = "matched", arm, f"vt{i:02d}"
            if len(summaries[k]) != 16 or len(parents[k]) != 16:
                raise ValueError(f"Missing parents for {k}")
            rows.append(np.mean(summaries[k], axis=0) * 100)
        matched[arm] = np.asarray(rows)
    descriptive = {}
    for pan, arm in sorted({(p, a) for p, a, _ in summaries}):
        families = [rows for (p, a, _), rows in summaries.items() if (p, a) == (pan, arm)]
        avg = np.mean([np.mean(x, axis=0) for x in families], axis=0) * 100
        descriptive[f"{pan}/{arm}"] = dict(n=sum(map(len, families)), families=len(families),
                                           pct=dict(zip(METRICS, avg.tolist())))
    return matched, descriptive


def report(root, plan):
    base = root / "mixed"
    outputs = {j: base / "runs" / j / "scored.json.gz" for j in JOBS}
    missing = [j for j, path in outputs.items() if not path.is_file()]
    if missing:
        raise ValueError(f"Missing full mixed runs: {missing}")
    v1 = probes.load(root / "vt", "k0-o22")
    panels = {m: mixed_data.panel(v1, mixed_data.design(v1["families"], m)) for m in (0, 1)}
    counts, encodings, cells = {}, {}, {}
    for j, path in outputs.items():
        b, m, a = JOBS[j]
        obj = json.loads(gzip.decompress(path.read_bytes()))
        rec = obj["receipt"]
        audit = plan["panels"][f"{b}-m{m}"]
        if (rec["job"] != j or rec["plan"] != digest(plan) or rec["steps"] != 682
                or rec["audit"] != digest(audit) or rec["base"]["sha256"] != plan["base"]["sha256"]
                or digest(panels[m]) != audit["evaluation_sha256"]):
            raise ValueError(f"Stale packet: {j}")
        encoding = rec["encoding_sha256"], rec["target_tokens"]
        if encodings.setdefault((b, m), encoding) != encoding:
            raise ValueError("Different training inputs in an optimizer pair")
        cells[b, m, a], tabs = score(panels[m], obj["predictions"])
        counts[j] = dict(arms=tabs, receipt=rec)
    comparisons = intervals(cells)
    excluded = {r["family_id"] for rows in panels.values() for r in rows
                if r["panel"] == "matched" and not r["both_always_path"]}
    if excluded != {"vt03"}:
        raise ValueError("Unexpected support for the path-exposure control")
    output = dict(base=GROUP, jobs=counts, contrasts=comparisons, draws=DRAWS,
                  both_always_path=intervals(cells, drop=3),
                  unit="family", seed=SEED, metric_order=list(METRICS),
                  definition="swap minus seen, in percentage points")
    save(base / "summary.json", output)
    print("Primary interaction", comparisons["all/muon_minus_adamw/fixed_minus_rotating"])
    return output
