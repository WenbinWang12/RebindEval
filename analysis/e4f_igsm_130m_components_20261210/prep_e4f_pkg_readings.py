"""Per-cell E4F readings from a delivered component package, in the shape prep_e4f_components.py takes.

Read-only. It opens the package zip, reads the final-step COMPLETE.json of every cell and recomputes the
quantities of the registered readings file (figs/data/e4f_readings_20261206.json):

    <probe>_top    mean over the families of the most frequent level (level 0) of the official accuracy, in percent
    <probe>_tiers  the same per level, levels 0..3
    <probe>_all    the mean of the four tier means
    <probe>_items  the number of scored items
    train_nll      the mean gold negative log-likelihood of the M probe over its families

Nothing is interpolated or rescored: the numbers come from the summaries the registered evaluator wrote.

    python -I e4f_pkg_readings.py <package.zip> <size tag> <out.json> [<step>]

<size tag> is the key the readings file uses ("130m", "1.2b"); cell ids may spell it differently.
"""
import collections
import json
import re
import sys
import zipfile

PROBES = ("M", "G1", "G2")


def mean(xs):
    return sum(xs) / len(xs)


def read_cell(summaries):
    out = {}
    for probe in PROBES:
        s = summaries.get(probe)
        if s is None:
            continue
        fam = s["family"]
        by_level = collections.defaultdict(list)
        for f in fam.values():
            by_level[f["level"]].append(f["official"] * 100.0)
        levels = sorted(by_level)
        tiers = [mean(by_level[lv]) for lv in levels]
        out[probe + "_top"] = mean(by_level[0])
        out[probe + "_tiers"] = [round(t, 4) for t in tiers]
        out[probe + "_all"] = mean(tiers)
        out[probe + "_items"] = sum(f["n"] for f in fam.values())
    m = summaries.get("M")
    if m is not None:
        nll = [f["gold_nll"] for f in m["family"].values() if f.get("gold_nll") is not None]
        if nll:
            out["train_nll"] = mean(nll)
    return out


def main():
    pkg, size, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    step = int(sys.argv[4]) if len(sys.argv) > 4 else 682
    z = zipfile.ZipFile(pkg)
    pat = re.compile(r"/components/([^/]+)/evaluations/([^/]+)/step0*%d/COMPLETE\.json$" % step)
    out = {}
    for name in z.namelist():
        m = pat.search(name)
        if not m:
            continue
        block, cell = m.group(1), m.group(2)
        d = json.loads(z.read(name))
        if d.get("status") != "pass":
            raise SystemExit("cell %s step %d is not a pass" % (cell, step))
        if d.get("cell") != cell:
            raise SystemExit("cell id mismatch in %s" % name)
        parts = cell.split("-")
        # e4f-igsm-<size>-<source>-<arm>-<rot>-<seed>
        if parts[0] != "e4f" or parts[1] != "igsm":
            raise SystemExit("unexpected cell id %s" % cell)
        src = parts[3]
        arm = "-".join(parts[4:-2])
        if src not in ("A", "M"):
            raise SystemExit("unexpected source in %s" % cell)
        if "-".join(parts[-2:]) != block:
            raise SystemExit("cell %s does not sit in block %s" % (cell, block))
        key = "%s/%s/%s/%s" % (size, block, src, arm)
        if key in out:
            raise SystemExit("two cells for %s" % key)
        out[key] = read_cell(d["summaries"])
    json.dump(out, open(out_path, "w", encoding="utf-8", newline="\n"), indent=1, sort_keys=True)
    blocks = sorted({k.split("/")[1] for k in out})
    arms = sorted({k.split("/")[3] for k in out})
    print("cells %d, blocks %d %s, arms %d" % (len(out), len(blocks), blocks, len(arms)))
    print("arms:", arms)


main()
