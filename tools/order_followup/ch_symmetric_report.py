"""Recheck OSU symmetric crossover results and compute paired contrasts on CPU."""
import csv
import gzip
import hashlib
import json
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import ch_grid, ch_history, ch_transfer, target_report
from .mixed_data import digest

ROOT = Path(__file__).resolve().parents[2] / 'runs/symmetric_switch_20261229'
ARCHIVE = ROOT / 'sym_results_20261229.tar'
SHA256 = 'fd3927242bde30c3df9fa46c281abfd05888314962ba6cbc3d111b3a2de89071'
EXTRA = ('aligned', 'choose_unready_conflict', 'choose_unready_aligned', 'valid_conflict')
KEYS = (*ch_history.KEYS, *EXTRA)
ARMS = ('adamw', 'muon')


def collect():
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == SHA256
    reference = grid_ids = None
    data, ends = {}, []
    with tarfile.open(ARCHIVE) as archive:
        def read(path):
            raw = archive.extractfile(path).read()
            return json.loads(gzip.decompress(raw) if path.endswith('.gz') else raw)
        plan = read('plan.json')
        assert plan == json.loads((ROOT / 'plan.json').read_bytes())
        schedule = plan['schedule']
        assert all(s[:341] == s[341:] for s in schedule.values())
        for key, exp in plan['jobs'].items():
            d = f'runs/{key}/'
            done = read(d + 'done.json')
            ends.append(done['end'])
            meta = done['meta']
            assert meta['experiment'] == exp and meta['key'] == key and meta['plan'] == digest(plan)
            r, s, m, a = [exp[k] for k in ('rotation', 'seed', 'mirror', 'arm')]
            identity = digest([digest(plan), key])
            history = {}
            for label in ('fork', 'adamw_405', 'adamw_682', 'muon_405', 'muon_682'):
                b, step = ('', 341) if label == 'fork' else (label.split('_')[0], int(label[-3:]))
                packet = read(d + label + '.json.gz')
                summary = done['result'][label]
                log = packet['metrics']
                assert packet['identity'] == identity and packet['label'] == label
                assert packet['receipt'] == digest([identity, label, log])
                assert packet['step'] == summary['step'] == len(log) == step
                assert packet['monitor'] == summary['monitor'] and np.isfinite(packet['monitor'])
                if b:
                    assert log[:341] == history['fork']
                if step == 682:
                    assert log[:405] == history[b + '_405']
                history[label] = log
                for i, row in enumerate(log):
                    opt = a if i < 341 else b
                    assert row['arm'] == opt and row['step'] == i + 1
                    assert row['lr'] == schedule[opt][i] and row['aux_lr'] == schedule['aux'][i]
                grid = packet['grid']
                ids = [x['id'] for x in grid['rows']]
                grid_ids = grid_ids or ids
                assert ids == grid_ids and len(ids) == 2048 and all(x['h'] == 2*m-1 for x in grid['rows'])
                for k, v in ch_grid.summarize(grid['rows']).items():
                    assert v == grid[k] == summary[k]
                transfer = packet['transfer']
                assert ch_transfer.summarize(transfer['predictions']) == transfer['macro'] == summary['transfer']
                z, reference = ch_history.extract(packet, reference)
                extra = [[v[k] for k in EXTRA] for f, v in sorted(grid['by_family'].items())]
                path = (a[:1] + b[:1]).upper()
                data[step, path, r, s, m] = (np.column_stack((z, extra)), packet['monitor'])
    assert len(data) == 80 and len(ends) == 16
    print('Last endpoint', datetime.fromtimestamp(max(ends), timezone(timedelta(hours=8))))
    return data


def main():
    if not __debug__:
        raise RuntimeError('Run without -O to enable result checks')
    data = collect()
    orders = sorted({(r, s) for t, p, r, s, m in data})
    assert [r for r, s in orders] == [0, 0, 2, 2]
    out = ROOT / 'report'
    out.mkdir(exist_ok=True)
    cells = {}
    with (out/'means.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['step', 'path', 'train_M', *KEYS])
        for t, p in sorted({k[:2] for k in data}):
            rows = [data[t,p,r,s,m] for r,s in orders for m in (0,1)]
            x = np.array([v for v,l in rows]).reshape(4,2,16,len(KEYS)).mean(1)
            cells[t,p] = x
            writer.writerow([t,p,np.mean([l for v,l in rows]),*x.mean((0,1))])
    diffs = {'first_341':cells[341,'M'] - cells[341,'A']}
    for t in (405, 682):
        aa,am,ma,mm = [cells[t,p] for p in ('AA','AM','MA','MM')]
        for name, delta in [('AM-MA', am-ma), ('MM-AA', mm-aa), ('MA-AA', ma-aa), ('MM-AM', mm-am),
                            ('AM-AA', am-aa), ('MM-MA', mm-ma), ('first', (ma+mm-aa-am)/2),
                            ('second', (am+mm-aa-ma)/2), ('interaction', mm-ma-am+aa)]:
            diffs[f'{name}_{t}'] = delta
    diffs['first_682_minus_341'] = diffs['first_682'] - diffs['first_341']
    ci = target_report._intervals(np.concatenate(list(diffs.values()), axis=2), legacy=False)['crossed']
    with (out/'contrasts.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['contrast','measure','mean','lo95','hi95',*[s for r,s in orders]])
        for j,(name,delta) in enumerate(diffs.items()):
            for i,metric in enumerate(KEYS):
                writer.writerow([name,metric,delta[:,:,i].mean(),*ci[j*len(KEYS)+i],*delta[:,:,i].mean(1)])


if __name__ == '__main__':
    main()
