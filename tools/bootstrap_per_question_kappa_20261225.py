import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--input', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--B', type=int, default=20000)
ap.add_argument('--seed', type=int, default=20261225)
a = ap.parse_args()
r = json.load(open(a.input))
rng = np.random.default_rng(a.seed)
out = {}


def fit(v, noise=False):
    ss, hh, nn, sh, sn, hn, ds, dh, dn = v
    if noise:
        G = np.array([[ss, sh, sn], [sh, hh, hn], [sn, hn, nn]], float)
        b = np.array([ds, dh, dn], float)
        c = np.linalg.lstsq(G, b, rcond=None)[0]
    else:
        G = np.array([[ss, sh], [sh, hh]], float)
        b = np.array([ds, dh], float)
        c = np.linalg.solve(G, b)
    return abs(c[1]) / max(abs(c[0]), 1e-30)


for d, rows in r.items():
    arr = np.array([[fit(x, False), fit(x, True)] for x in rows], float)
    idx = rng.integers(len(arr), size=(a.B, len(arr)))
    bs = arr[idx].mean(axis=1)
    out[d] = {}
    for j, k in enumerate(['two_component', 'three_component_with_noise']):
        out[d][k] = {
            'question_mean': float(arr[:, j].mean()),
            'question_median': float(np.median(arr[:, j])),
            'bootstrap_ci95': [float(np.quantile(bs[:, j], .025)), float(np.quantile(bs[:, j], .975))],
            'n': len(arr),
            'values': arr[:, j].tolist(),
        }
Path(a.out).write_text(json.dumps(out, indent=2), encoding='utf-8')
print(json.dumps(out, indent=2))
