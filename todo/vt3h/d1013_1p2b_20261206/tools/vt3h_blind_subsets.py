"""Build filtered copies of a VT3H report directory so that the UNMODIFIED pilot_calibrate.py
(--read mean: Rebind, mean over both optimizers, nothing per optimizer) can be run on a subset of
cells. This script never opens an evaluation file's contents: it filters CAMPAIGN.json cells by
world and regime and copies each kept cell's final-step COMPLETE.json byte for byte.
usage: vt3h_blind_subsets.py <report dir> <out dir> <label>"""
import json, shutil, sys
from pathlib import Path
rep, out, label = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
camp = json.loads((rep / "CAMPAIGN.json").read_text(encoding="utf-8"))
subsets = {"pilotshape_w0_anchor_unc": lambda c: c["world"] == 0 and c["regime"] == "anchor_unc"}
for r in ("anchor_cov", "perm_cov", "anchor_unc", "perm_unc"):
    subsets["regime_" + r] = (lambda c, r=r: c["regime"] == r)
subsets["block_unc"] = lambda c: c["regime"].endswith("_unc")
subsets["block_cov"] = lambda c: c["regime"].endswith("_cov")
subsets["all"] = lambda c: True
for name, keep in subsets.items():
    cells = [c for c in camp["cells"] if keep(c)]
    opts = sorted({c["optimizer"] for c in cells})
    assert opts == ["adamw", "muon"] and len(cells) % 2 == 0, (name, opts, len(cells))
    d = out / f"{label}__{name}__n{len(cells)}"
    d.mkdir(parents=True)
    (d / "CAMPAIGN.json").write_text(json.dumps({**camp, "cells": cells}), encoding="utf-8")
    for c in cells:
        step = "step%04d" % max(c["eval_steps"])
        src = rep / "evaluations" / c["id"] / step / "COMPLETE.json"
        dst = d / "evaluations" / c["id"] / step
        dst.mkdir(parents=True)
        shutil.copyfile(src, dst / "COMPLETE.json")
print("built", len(subsets), "subsets for", label)
