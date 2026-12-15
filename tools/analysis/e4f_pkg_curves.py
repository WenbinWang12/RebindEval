"""Per-step curves of E4F iGSM cells from a delivered package, in the format of analyze_e1.py's curves_long.csv.

Read-only. A delivered package carries, for every cell and evaluation step, the COMPLETE.json the registered
evaluator wrote; its "summaries" block holds the same per-family and per-unit records as the <probe>_SUMMARY.json
files that the registered analyze_e1.py (sha256 df61a2d3...) reads on the host. This script builds the rows of
curves_long.csv from those records with the table construction of analyze_e1.py, line for line:

    M and G1: one row per family  (unit = family, acc = official, nll = gold_nll)
    G2:       one row per unit    (family = the part of the unit name before "/", level = the level of that family)

Cell metadata (source, optimizer, rotation, order seed) comes from the CAMPAIGN.json of the block inside the package.
Nothing is rescored or interpolated. One extra first column, "campaign", names "<size>/<stage>/<block>".

    python -I e4f_pkg_curves.py <package.zip | directory> <out.csv> [<regex a cell id must match>]

Check before use: run it over a package for which the host also published a curves_long.csv from the unmodified
analyze_e1.py and compare (compare_curves.py beside this file).
"""
import csv
import json
import re
import sys
import zipfile
from pathlib import Path

PAT = re.compile(r"(?:^|/)igsm/([^/]+)/([^/]+)/([^/]+)/evaluations/([^/]+)/step(\d+)/COMPLETE\.json$")
FIELDS = ["campaign", "cell", "source", "optimizer", "rotation", "seed", "step", "probe", "unit", "family", "level",
          "acc", "nll"]


class Tree:
    """Names and bytes of a zip file or of a directory, with forward-slash relative names."""

    def __init__(self, path):
        self.path = Path(path)
        if self.path.is_dir():
            self.zip = None
            self.names = sorted(p.relative_to(self.path).as_posix() for p in self.path.rglob("*") if p.is_file())
        else:
            self.zip = zipfile.ZipFile(self.path)
            self.names = sorted(self.zip.namelist())

    def read(self, name):
        if self.zip is None:
            return (self.path / name).read_bytes()
        return self.zip.read(name)


def main():
    tree = Tree(sys.argv[1])
    only = re.compile(sys.argv[3]) if len(sys.argv) > 3 else None
    campaigns = {}
    rows, cells, steps = [], set(), 0
    for name in tree.names:
        m = PAT.search(name)
        if not m:
            continue
        size, stage, block, cell, step = m.group(1), m.group(2), m.group(3), m.group(4), int(m.group(5))
        if only is not None and not only.search(cell):
            continue
        key = f"{size}/{stage}/{block}"
        if key not in campaigns:
            cname = name[:m.start(4)].rsplit("evaluations/", 1)[0] + "CAMPAIGN.json"
            if cname not in tree.names:
                raise SystemExit(f"no CAMPAIGN.json for {key} in the package ({cname})")
            campaigns[key] = {c["id"]: c for c in json.loads(tree.read(cname))["cells"]}
        if cell not in campaigns[key]:
            raise SystemExit(f"cell {cell} is not a cell of campaign {key}")
        meta = campaigns[key][cell]
        if step not in meta["eval_steps"]:
            raise SystemExit(f"cell {cell}: step {step} is not a registered evaluation step")
        d = json.loads(tree.read(name))
        if d.get("status") != "pass" or d.get("cell") != cell or d.get("step") != step:
            raise SystemExit(f"{name}: not a pass record of {cell} step {step}")
        base = {"campaign": key, "cell": cell, "source": meta["source"], "optimizer": meta["optimizer"],
                "rotation": meta["rotation"], "seed": meta["order_seed"], "step": step}
        for probe in ("M", "G1", "G2"):
            summary = d["summaries"][probe]
            level = {f: v["level"] for f, v in summary["family"].items()}
            if probe == "G2":
                for unit, v in summary["unit"].items():
                    rows.append({**base, "probe": probe, "unit": unit, "family": unit.split("/")[0],
                                 "level": level[unit.split("/")[0]], "acc": v["official"], "nll": v["gold_nll"]})
            else:
                for fam, v in summary["family"].items():
                    rows.append({**base, "probe": probe, "unit": fam, "family": fam, "level": v["level"],
                                 "acc": v["official"], "nll": v["gold_nll"]})
        cells.add(cell)
        steps += 1
    if not rows:
        raise SystemExit("no evaluation record matched")
    with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"campaigns {len(campaigns)} cells {len(cells)} cell-steps {steps} rows {len(rows)}")
    for key in sorted(campaigns):
        n = len({r['cell'] for r in rows if r['campaign'] == key})
        print(f"  {key}: {n} cell(s)")


if __name__ == "__main__":
    main()
