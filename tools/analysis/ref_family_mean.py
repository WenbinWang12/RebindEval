"""Final-step, level-0, family-mean G2 of every cell in a curves file (the tab:igsmcomp estimator), for plumbing checks.

    python -I ref_family_mean.py <curves_long.csv[.gz]> [<cell regex>]
"""
import collections
import csv
import gzip
import io
import re
import sys

path = sys.argv[1]
pat = re.compile(sys.argv[2]) if len(sys.argv) > 2 else None
raw = gzip.open(path, "rb").read() if path.endswith(".gz") else open(path, "rb").read()
acc = collections.defaultdict(lambda: collections.defaultdict(list))
last = collections.defaultdict(int)
for r in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
    if r["probe"] != "G2" or r["level"] != "0" or (pat and not pat.search(r["cell"])):
        continue
    key = (r["campaign"], r["cell"])
    step = int(r["step"])
    last[key] = max(last[key], step)
    acc[(key, step)][r["family"]].append(float(r["acc"]))
for key in sorted(last):
    fam = acc[(key, last[key])]
    fm = 100 * sum(sum(v) / len(v) for v in fam.values()) / len(fam)
    units = [x for v in fam.values() for x in v]
    print(f"{key[0]:28s} {key[1]:44s} step {last[key]} families {len(fam)} units {len(units)} "
          f"family-mean {fm:.4f} unit-mean {100 * sum(units) / len(units):.4f}")
