"""CPU helpers shared by the 2026-12-29 follow-ups: result stores, family tables, paired intervals.

The three reports read endpoint packets written by ch_symmetric, ch_dataswitch and ch_spectral.
A packet holds the training log, the fixed-prefix grid, the paired Seen and Rebind generations
and the training-M loss of one model state. See FOLLOWUP_20261229.md.
"""
import csv
import gzip
import json
import tarfile
from pathlib import Path

import numpy as np

from . import ch_grid, ch_transfer, target_report
from .mixed_data import digest

TRANSFER = ("Seen", "Rebind", "Rebind_minus_Seen", "Rebind_answer", "Rebind_early_false")
# Present in both the fast and the decoded grid readout.
GRID = ("C", "H", "conflict", "aligned", "neutral_C", "neutral_H", "unready_top", "neutral_unready_top")
KEYS = TRANSFER + GRID
VERDICTS = ("supported", "same direction, interval includes zero",
            "opposite direction, interval includes zero", "contradicted")


class Store:
    """A result directory, or a tar of one, addressed by relative POSIX paths."""

    def __init__(self, path):
        self.path = Path(path)
        if self.path.is_dir():
            self.tar = None
        elif self.path.is_file():
            self.tar = tarfile.open(self.path)
            self.names = set(self.tar.getnames())
        else:
            raise FileNotFoundError(str(path))

    def has(self, rel):
        return rel in self.names if self.tar else (self.path / rel).is_file()

    def load(self, rel):
        raw = self.tar.extractfile(rel).read() if self.tar else (self.path / rel).read_bytes()
        return json.loads(gzip.decompress(raw) if rel.endswith(".gz") else raw)

    def close(self):
        if self.tar:
            self.tar.close()


def check_packet(packet, identity, label, step):
    """Receipt, step count and both summaries of one endpoint, recomputed from its rows."""
    log = packet["metrics"]
    if (packet["identity"] != identity or packet["label"] != label
            or packet["receipt"] != digest([identity, label, log])
            or packet["step"] != step or len(log) != step
            or [r["step"] for r in log] != list(range(1, step + 1))):
        raise ValueError(f"Endpoint {label} does not belong to this run")
    grid = packet["grid"]
    for k, v in ch_grid.summarize(grid["rows"]).items():
        if v != grid[k]:
            raise ValueError(f"Grid summary of {label} does not follow from its rows")
    transfer = packet["transfer"]
    if ch_transfer.summarize(transfer["predictions"]) != transfer["macro"]:
        raise ValueError(f"Transfer summary of {label} does not follow from its rows")
    if not np.isfinite(packet["monitor"]):
        raise ValueError(f"Nonfinite training loss at {label}")


def family_table(packet, reference=None):
    """Family means of one endpoint as a 16 x len(KEYS) array, families sorted by ID.

    Rates are in percent. ``reference`` is the row signature of an earlier packet. All packets of
    one report must score the same 512 texts.
    """
    by_family = packet["grid"]["by_family"]
    rows = packet["transfer"]["predictions"]
    signature = [(r["id"], r["arm"], r["prompt"], r["target"]) for r in rows]
    if reference is not None and reference != signature:
        raise ValueError("Endpoints were scored on different transfer texts")
    if len(rows) != 512 or len({r["id"] for r in rows}) != 512 or len(by_family) != 16:
        raise ValueError("Expected 512 transfer rows and 16 families")
    table = []
    for fid in sorted(by_family):
        seen, reb = ([r for r in rows if r["family_id"] == fid and r["arm"] == a] for a in ch_transfer.ARMS)
        if len(seen) != 16 or len(reb) != 16 or {r["parent_id"] for r in seen} != {r["parent_id"] for r in reb}:
            raise ValueError("Unpaired transfer rows in " + fid)
        s, r = (100 * np.mean([x["valid"] for x in group]) for group in (seen, reb))
        g = by_family[fid]
        table.append([s, r, r - s, 100 * np.mean([x["answer"] for x in reb]),
                      100 * np.mean([x["early_false"] for x in reb]), *[g[k] for k in GRID]])
    table = np.array(table, dtype=np.float64)
    macro = packet["transfer"]["macro"]
    expected = [100 * macro[k]["valid"] for k in ("seen", "rebind", "rebind_minus_seen")]
    if not np.isfinite(table).all() or not np.allclose(table.mean(0)[:3], expected):
        raise ValueError("Family table disagrees with the stored macro rates")
    return table, signature


def family_ids(packet):
    return sorted(packet["grid"]["by_family"])


def intervals(x):
    """95% percentile intervals of the mean of x[order, family, measure].

    20,000 paired draws resample families and, within each rotation stratum, training orders. The
    orders must be sorted by rotation with the same number in both strata.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[0] % 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite [order, family, measure] with balanced rotation strata")
    return target_report._intervals(x, legacy=False)["crossed"]


def verdict(mean, lo, hi, sign):
    """Words for a directional prediction. ``sign`` is +1 or -1."""
    if sign * lo > 0 and sign * hi > 0:
        return VERDICTS[0]
    if sign * lo < 0 and sign * hi < 0:
        return VERDICTS[3]
    return VERDICTS[1] if sign * mean > 0 else VERDICTS[2]


def contrast_rows(diffs, keys, orders):
    """One CSV row per contrast and measure: mean, interval and the per-order means."""
    names = list(diffs)
    ci = intervals(np.concatenate([diffs[n] for n in names], axis=2))
    out = []
    for j, name in enumerate(names):
        delta = diffs[name]
        for i, metric in enumerate(keys):
            lo, hi = ci[j * len(keys) + i]
            out.append([name, metric, float(delta[:, :, i].mean()), float(lo), float(hi),
                        *[float(v) for v in delta[:, :, i].mean(1)]])
    return ["contrast", "measure", "mean", "lo95", "hi95", *[str(s) for _, s in orders]], out


def write_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(obj, sort_keys=True, allow_nan=False, indent=1) + "\n").encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)
