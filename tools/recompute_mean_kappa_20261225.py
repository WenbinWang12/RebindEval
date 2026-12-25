import argparse
import json
from pathlib import Path

import torch

import role_gradient_decomp_20261225 as base

ap = argparse.ArgumentParser()
ap.add_argument('--mean-components', required=True)
ap.add_argument('--direction-components', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
c = torch.load(a.mean_components, map_location='cpu')
u = torch.load(a.direction_components, map_location='cpu')['update']
names = list(c['shared'])
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
upd = {n: u[n].to(device) for n in names}
dirs = {
    'gradient': upd,
    'p05': {n: base.spectral_power(x, .5) for n, x in upd.items()},
    'exact_orthogonal': {n: base.polar(x) for n, x in upd.items()},
    'muon_ns5': {n: base.ns5(x) for n, x in upd.items()},
    'adam_first_step': {n: x / (x.abs() + 1e-8) for n, x in upd.items()},
}


def fit(d):
    s = {n: c['shared'][n].to(device) for n in names}
    h = {n: c['pair'][n].to(device) for n in names}
    z = {n: c['noise'][n].to(device) for n in names}
    ss = hh = nn = sh = sn = hn = ds = dh = dn = 0.0
    for n in names:
        ss += float((s[n] * s[n]).sum())
        hh += float((h[n] * h[n]).sum())
        nn += float((z[n] * z[n]).sum())
        sh += float((s[n] * h[n]).sum())
        sn += float((s[n] * z[n]).sum())
        hn += float((h[n] * z[n]).sum())
        ds += float((d[n] * s[n]).sum())
        dh += float((d[n] * h[n]).sum())
        dn += float((d[n] * z[n]).sum())
    G = torch.tensor([[ss, sh, sn], [sh, hh, hn], [sn, hn, nn]], dtype=torch.float64)
    b = torch.tensor([ds, dh, dn], dtype=torch.float64)
    cc = torch.linalg.lstsq(G, b).solution
    G2 = G[:2, :2]
    c2 = torch.linalg.solve(G2, b[:2])
    return {
        'two_component': {
            'kappa_hat': abs(float(c2[1])) / abs(float(c2[0])),
            'shared_coefficient': float(c2[0]), 'pair_coefficient': float(c2[1]),
            'gram_condition': float(torch.linalg.cond(G2)),
        },
        'three_component_with_noise': {
            'kappa_hat': abs(float(cc[1])) / abs(float(cc[0])),
            'shared_coefficient': float(cc[0]), 'pair_coefficient': float(cc[1]),
            'noise_coefficient': float(cc[2]),
            'gram_condition': float(torch.linalg.cond(G)),
        },
    }


out = {k: fit(v) for k, v in dirs.items()}
Path(a.out).write_text(json.dumps(out, indent=2), encoding='utf-8')
print(json.dumps(out, indent=2))
