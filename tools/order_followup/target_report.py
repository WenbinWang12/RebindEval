"""Paired one-position intervention effects with independent order and family resampling.

All quantities use every parent. The four endpoints for a training order share
each draw, including both mirrored assignments and both optimizers. The same
family multiplicities apply to every endpoint. Rotations are fixed strata.
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import stats

ARMS = ("adamw", "muon")
HISTORIES = ("old", "control")
ROTATIONS = (0, 2)
LEGACY_SEED = 20261022
ORDERS_PER_ROTATION = 10
MODES = ("baseline", "targeted", "placebo")
OUTCOMES = ("valid", "answer")
METRICS = ("hit_t", "hit_u", *(f"{m}_{k}" for m in MODES for k in OUTCOMES),
           *(f"{m}_{change}_{k}" for m in MODES[1:] for change in ("gain", "help", "harm")
             for k in OUTCOMES),
           *(f"targeted_minus_placebo_{k}" for k in OUTCOMES))
PRIMARY = ("muon_minus_adamw", "old_minus_control", "targeted_minus_placebo_valid")


def _orders(outputs, legacy):
    orders = sorted({(r, s) for r, s, _, _ in outputs})
    n = 1 if legacy else ORDERS_PER_ROTATION
    if Counter(r for r, s in orders) != Counter({r: n for r in ROTATIONS}):
        raise ValueError("Missing or unbalanced rotation strata")
    seeds = {s for r, s in orders}
    if legacy:
        if len(seeds) != 1:
            raise ValueError("Legacy rotations must use the same training order")
    elif len(seeds) != len(orders) or LEGACY_SEED in seeds:
        raise ValueError("Expected independent fresh training orders")
    expected = {(r, s, m, a) for r, s in orders for m in (0, 1) for a in ARMS}
    if expected != set(outputs):
        raise ValueError("Unpaired mirror or optimizer endpoints")
    return orders


def _features(row):
    flags = row["hit_t"], row["hit_u"]
    scores = tuple(row[m][k] for m in MODES for k in OUTCOMES)
    if any(x not in (True, False) for x in flags + scores) or all(flags):
        raise ValueError("Invalid outcome or overlapping triggers")
    if any(flags) and not row.get("replay_checked", True):
        raise ValueError("Unchecked replay")
    base = row["baseline"]
    for hit, mode in zip(flags, MODES[1:]):
        if not hit and any(row[mode].get(k) != base.get(k)
                           for k in (*OUTCOMES, "generated_text", "stop_reason")):
            raise ValueError("An untriggered output changed")
    gains = []
    for mode in MODES[1:]:
        d = tuple(int(row[mode][k])-int(base[k]) for k in OUTCOMES)
        gains.extend((*d, *(x > 0 for x in d), *(x < 0 for x in d)))
    direct = tuple(int(row["targeted"][k])-int(row["placebo"][k]) for k in OUTCOMES)
    return flags + scores + tuple(gains) + direct


def _collect(outputs, orders):
    # Pair by semantic identifiers, never the ordering of rows on disk.
    first = outputs[(*orders[0], 0, ARMS[0])]
    parents = sorted({(r["family_id"], r["parent_id"]) for r in first})
    support = Counter(f for f, _ in parents)
    if len(support) < 2:
        raise ValueError("Fewer than two families")
    families = sorted(support)
    families_index = {f:i for i,f in enumerate(families)}
    keys = {(f, p, b, w) for f,p in parents for b in (0,1) for w in ("x","y")}
    reference = {(r["family_id"], r["parent_id"], r["background"], r["word"]):r["id"]
                 for r in first}
    if set(reference) != keys or len(set(reference.values())) != len(keys):
        raise ValueError("Incomplete panel or duplicate text ID")
    # There is one word for each history per mirror and background. Each
    # parent contributes 2 mirrors x 2 backgrounds per history and optimizer.
    x = np.zeros((len(orders), len(families), 2, 2, len(METRICS)), dtype=np.float64)
    for i, (rotation, seed) in enumerate(orders):
        for a, arm in enumerate(ARMS):
            for m, old in enumerate(("y", "x")):
                rows = outputs[rotation, seed, m, arm]
                seen = set()
                for row in rows:
                    f, p = row["family_id"], row["parent_id"]
                    key = f, p, row["background"], row["word"]
                    if key in seen or key not in reference or row["id"] != reference[key]:
                        raise ValueError(f"Unpaired record {key} at {rotation,seed,m,arm}")
                    seen.add(key)
                    history = int(row["word"] != old)
                    x[i, families_index[f], a, history] += _features(row)
                if seen != keys:
                    raise ValueError(f"Missing matched records at {rotation,seed,m,arm}")
    counts = []
    raw = x.sum(axis=(0,1))
    for a, arm in enumerate(ARMS):
        for h, hist in enumerate(HISTORIES):
            counts.append(dict(arm=arm, history=hist, n=len(orders)*len(parents)*4,
                               **dict(zip(METRICS, raw[a,h].astype(int).tolist()))))
    x *= 100. / (4*np.array([support[f] for f in families])[None,:,None,None,None])
    # Form every paired difference before taking any bootstrap draws.
    x = np.concatenate((x, x[:,:,:,0:1]-x[:,:,:,1:2]), axis=3)
    x = np.concatenate((x, x[:,:,1:2]-x[:,:,0:1]), axis=2)
    labels = [(a, h, k) for a in (*ARMS, "muon_minus_adamw")
              for h in (*HISTORIES, "old_minus_control") for k in METRICS]
    return x.reshape(len(orders), len(families), -1), labels, support, counts


def _draws(rng, n):
    return rng.multinomial(n, np.full(n, 1./n), size=stats.DRAWS) / n


def _intervals(x, legacy):
    """Pointwise percentile intervals. Family and order draws are independent."""
    n, f, m = x.shape
    rng = np.random.default_rng(stats.SEED)
    fw = _draws(rng, f)
    def limits(draws):
        return np.quantile(draws, [.025, .975], axis=0).T
    result = {"family":limits(fw @ x.mean(axis=0))}
    if legacy:
        return result
    # Orders sorted by rotation. Independent multinomials even when strata
    # have the same size. Never pair k0 seed i with k2 seed i.
    sw = np.concatenate([_draws(rng, n//2), _draws(rng, n//2)], axis=1) / 2
    result["seed"] = limits(sw @ x.mean(axis=1))
    # Batch the crossed product to avoid materializing draws x seed x family x metric.
    both = np.empty((stats.DRAWS, m))
    for start in range(0, stats.DRAWS, 512):
        sl = slice(start, start+512)
        w = sw[sl,:,None] * fw[sl,None,:]
        both[sl] = w.reshape(-1, n*f) @ x.reshape(n*f, m)
    result["crossed"] = limits(both)
    return result


def report(outputs, out, legacy=False):
    """Summarize either the complete fresh experiment or the separate legacy check."""
    out = Path(out)
    dst = out / "summary.json"
    if dst.exists() and json.loads(dst.read_bytes())["legacy"] != legacy:
        raise ValueError("Use separate directories for legacy and fresh reports")
    orders = _orders(outputs, legacy)
    x, labels, support, counts = _collect(outputs, orders)
    means = x.mean(axis=(0,1))
    intervals = _intervals(x, legacy)
    effects = []
    for j, (arm, history, metric) in enumerate(labels):
        item = dict(arm=arm, history=history, metric=metric, mean=float(means[j]))
        for axis in ("seed", "family", "crossed"):
            lo, hi = intervals[axis][j].tolist() if axis in intervals else (None, None)
            item[axis+"_lo95"], item[axis+"_hi95"] = lo, hi
        effects.append(item)
    def entries(vals, **keys):
        return [dict(**keys,arm=a,history=h,metric=k,mean=float(v))
                for (a,h,k),v in zip(labels, vals, strict=True)]
    by_seed, by_family, by_rotation = [], [], []
    for seed in sorted({s for _,s in orders}):
        ii = [i for i,(_,s) in enumerate(orders) if s==seed]
        by_seed.extend(entries(x[ii].mean(axis=(0,1)), seed=seed,
                               rotation="both" if legacy else orders[ii[0]][0]))
    for j, f in enumerate(sorted(support)):
        by_family.extend(entries(x[:,j].mean(axis=0), family=f, parents=support[f]))
    for rot in ROTATIONS:
        ii = [i for i,(r,_) in enumerate(orders) if r==rot]
        by_rotation.extend(entries(x[ii].mean(axis=(0,1)), rotation=rot))
    primary_index = labels.index(PRIMARY)
    primary_cells = [dict(rotation=r, seed=s, family=f, parents=support[f],
                          effect_pp=float(x[i,j,primary_index]))
                     for i,(r,s) in enumerate(orders) for j,f in enumerate(sorted(support))]
    summary = dict(legacy=legacy, endpoints=len(outputs), orders=len({s for _,s in orders}),
                   orders_by_rotation={str(k):[s for r,s in orders if r==k] for k in ROTATIONS},
                   families=len(support), parents=sum(support.values()), draws=stats.DRAWS,
                   bootstrap_seed=stats.SEED, primary=effects[primary_index],
                   estimand="(targeted - placebo) x (old - control) x (Muon - AdamW), final validity",
                   units="Percent for rates, percentage points for changes and contrasts",
                   weights="Equal backgrounds, mirrors, parents within family, families, orders within rotation, rotations",
                   history="Old is y on mirror 0 and x on mirror 1. All nontriggers included.",
                   intervals="Pointwise 95% paired percentile. Seed fixes families and stratifies by rotation. "
                             "Family fixes checkpoints. Crossed independently resamples both dimensions. "
                             "One shared legacy order permits only a family interval.",
                   scope="Fixed 300M base and rotations. Order seeds vary training order. "
                         "Reusing the same family panel leaves between-family uncertainty.")
    for name, rows in (("effects",effects), ("by_seed",by_seed), ("by_family",by_family),
                       ("by_rotation",by_rotation), ("primary_cells",primary_cells), ("raw_counts",counts)):
        stats.save_csv(out/(name+".csv"),rows)
    tmp = dst.with_suffix(".json.part")
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(dst)
    return summary
