"""Compare two curves_long.csv files on the rows they share.

    python -I compare_curves.py <a.csv[.gz]> <b.csv[.gz]>

A row is keyed by (cell, step, probe, unit). For every key present in both files the other fields of
curves_long.csv (source, optimizer, rotation, seed, family, level, acc, nll) must be equal, numbers as floats.
A "campaign" column, if present, is ignored. Exit status 0 only if at least one key is shared and none differs.
"""
import csv
import gzip
import io
import sys

TEXT = ("source", "optimizer", "family")
NUM = ("rotation", "seed", "level", "acc", "nll")


def load(path):
    raw = gzip.open(path, "rb").read() if path.endswith(".gz") else open(path, "rb").read()
    out = {}
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        key = (r["cell"], int(r["step"]), r["probe"], r["unit"])
        if key in out:
            raise SystemExit(f"{path}: duplicate row {key}")
        out[key] = tuple(r[k] for k in TEXT) + tuple(float(r[k]) for k in NUM)
    return out


a, b = load(sys.argv[1]), load(sys.argv[2])
shared = sorted(set(a) & set(b))
bad = [k for k in shared if a[k] != b[k]]
cells = sorted({k[0] for k in shared})
print(f"rows: {len(a)} and {len(b)}; shared {len(shared)} over {len(cells)} cell(s); differing {len(bad)}")
for k in bad[:10]:
    print("  differs:", k, a[k], b[k])
only_a = sorted({k[0] for k in a} - {k[0] for k in b})
only_b = sorted({k[0] for k in b} - {k[0] for k in a})
print(f"cells only in the first file: {len(only_a)}; only in the second: {len(only_b)}")
sys.exit(0 if shared and not bad else 1)
