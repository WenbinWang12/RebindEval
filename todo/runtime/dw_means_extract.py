"""Collect the model-level summaries of every DW_SPECTRA.json under a directory (2026-12-06).

DW_SPECTRA.json is what the spectra daemons write per run: the singular values of dW = W_finetuned - W_pretrained
for every hidden matrix, and under "param_weighted_model_mean" the parameter-weighted means over the hidden
matrices of the stable rank, the effective rank as a fraction of min(m, n), E_16 and the relative size
||dW||_F / ||W_pretrained||_F. The paper's tab:dwmetrics uses those four means and nothing else, so this prints
them and leaves the singular values where they are. With --sigma it adds, per run that has a DW_SIGMA.npz beside
it, the median over the hidden matrices of sigma_i / sigma_1 (what the spectrum figure plots).

Reads only. No GPU. Prints one JSON object: {"<path relative to the directory>/<run>": {...}}.

Usage: python -I dw_means_extract.py <directory> [--sigma] [--match <substring>] > dw_means.json
"""
import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("directory", type=Path)
ap.add_argument("--sigma", action="store_true")
ap.add_argument("--match", default="")
args = ap.parse_args()

out = {}
for f in sorted(args.directory.rglob("DW_SPECTRA.json")):
    rel = f.parent.relative_to(args.directory).as_posix()
    if args.match and args.match not in rel:
        continue
    d = json.load(open(f))
    mm = d["param_weighted_model_mean"]
    rec = {"step": d.get("step"), "layers": d.get("layers"), "hidden_matrices": d.get("hidden_matrices"),
           "effective_rank_frac": mm["effective_rank_over_min_dim"], "E16": mm["E_16"],
           "stable_rank": mm["stable_rank"], "rel_size": mm["rel_update"]}
    if args.sigma:
        npz = f.with_name("DW_SIGMA.npz")
        if npz.is_file():
            import numpy as np
            z = np.load(npz)
            n = min(len(z[k]) for k in z.files)
            rec["sigma_matrices"] = len(z.files)
            rec["median_sigma_ratio"] = [round(float(x), 6) for x in
                                         np.median(np.stack([z[k][:n] / z[k][0] for k in sorted(z.files)]), axis=0)]
        else:
            rec["median_sigma_ratio"] = None
    out[rel] = rec
json.dump(out, sys.stdout)
print(json.dumps({"runs": len(out)}), file=sys.stderr)
