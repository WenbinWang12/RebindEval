"""Paired means. Slots within parent, parents within family, fixed checkpoint pairs last."""
from collections import defaultdict
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

DRAWS, SEED = 20_000, 20261227


@lru_cache(None)
def weights(n):
    return np.random.default_rng(SEED).multinomial(n, np.ones(n)/n, size=DRAWS)/n


def reduce_families(rows):
    parents = defaultdict(list)
    for family, parent, value in rows:
        if not np.isfinite(value):
            raise ValueError("Nonfinite observation")
        parents[family, parent].append(value)
    families = defaultdict(list)
    for (family, _), values in parents.items():
        families[family].append(float(np.mean(values)))
    return {f:float(np.mean(v)) for f,v in sorted(families.items())}


def average(cells):
    if not cells or any(x.keys()!=cells[0].keys() for x in cells):
        raise ValueError("Inconsistent family support")
    return {k:float(np.mean([x[k] for x in cells])) for k in sorted(cells[0])}


def diff(b,a):
    if b.keys()!=a.keys():
        raise ValueError("Unpaired families")
    return {k:b[k]-a[k] for k in b}


def ci(fs):
    x = np.array([fs[k] for k in sorted(fs)])
    if len(x) < 2:
        return None,None
    y = np.einsum("ij,j->i",weights(len(x)),x)
    return np.quantile(y,[.025,.975]).tolist()


def save_csv(path,rows):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    if not rows:
        raise ValueError(f"Empty report {path.name}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
