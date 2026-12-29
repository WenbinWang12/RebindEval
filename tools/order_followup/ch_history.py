"""Post hoc comparison of the two original optimizers along the saved training forks.

Run from the workspace via python -m tools.order_followup.ch_history.
No training or new decoding. Keep both mirrors and all policy paths paired.
"""
import csv
import gzip
import json
import tarfile
from pathlib import Path

import numpy as np

from . import target_report

ROOT = Path(__file__).resolve().parents[2]/'runs/mechanism_ch_20261228'
GRID = ('C', 'H', 'conflict', 'neutral_C', 'neutral_H')
KEYS = ('Seen', 'Rebind', 'Rebind_minus_Seen', 'Rebind_answer', *GRID)


def extract(obj, reference):
    by_family = obj['grid']['by_family']
    rows = obj['transfer']['predictions']
    signature = [(r['id'], r['arm'], r['prompt'], r['target']) for r in rows]
    if reference is None:
        reference = signature
    assert reference == signature and len(set(r['id'] for r in rows)) == len(rows) == 512
    assert len(by_family) == 16
    y = []
    for family in sorted(by_family):
        buckets = {a:[r for r in rows if r['family_id']==family and r['arm']==a]
                   for a in ('seen','rebind')}
        seen, reb = buckets.values()
        assert len(seen)==len(reb)==16 and {r['parent_id'] for r in seen}=={r['parent_id'] for r in reb}
        v1, v2 = [100*np.mean([r['valid'] for r in b]) for b in (seen, reb)]
        g = by_family[family]
        y.append([v1,v2,v2-v1,100*np.mean([r['answer'] for r in reb]),*[g[c] for c in GRID]])
    result = np.array(y)
    cols = [obj['transfer']['macro'][k]['valid']*100 for k in ('seen','rebind','rebind_minus_seen')]
    assert np.allclose(result.mean(0)[:3], cols)
    return result, reference


def main():
    data = {}
    reference = None
    with tarfile.open(ROOT/'ch_results_verified_20261229.tar') as archive:
        plan = json.load(archive.extractfile('plan.json'))
        for key,e in plan['spec']['B'].items():
            r,s,m,a = [e[k] for k in ('rotation','seed','mirror','arm')]
            for b in ('fork','adamw','muon'):
                f = archive.extractfile(f'B/{key}/{b}.json.gz')
                o = json.loads(gzip.decompress(f.read()))
                assert o['meta']['experiment']==e
                assert o['step']==(341 if b=='fork' else 405)
                assert all(t['arm']==a for t in o['metrics'][:341])
                assert all(t['arm']==b for t in o['metrics'][341:])
                z,reference = extract(o,reference)
                data[r,s,m,a,b] = (z,o['monitor'])
    orders = sorted(set(k[:2] for k in data))
    assert [r for r,s in orders] == [0,0,2,2]
    arms = ('adamw','muon')
    cells = {}
    for a in arms:
        for b in ('fork',*arms):
            ix = [[data[r,s,m,a,b] for m in range(2)] for r,s in orders]
            cells[a,b]=np.array([[x[0] for x in pair] for pair in ix]).mean(1)
            print(a,b,'train',np.mean([x[1] for pair in ix for x in pair]),
                  'mean',cells[a,b].mean((0,1)).round(5))
    a,m=arms
    aa,am,ma,mm = [cells[p,q] for p in arms for q in arms]
    diff = {
        "prior_341":cells[m,'fork']-cells[a,'fork'],
        "prior_405":(ma+mm-aa-am)/2,
        "suffix_405":(mm+am-ma-aa)/2,
        "prior_405_fixed_AdamW":ma-aa,
        "prior_405_fixed_Muon":mm-am,
        "switch_Muon_to_AdamW":ma-mm,
        "switch_AdamW_to_Muon":am-aa,
        "interaction_405":mm-ma-am+aa,
        "change_in_prior_gap":(ma+mm-aa-am)/2-(cells[m,'fork']-cells[a,'fork']),
    }
    joint=np.concatenate(list(diff.values()),axis=-1)
    ci = target_report._intervals(joint,legacy=False)['crossed']
    dest = ROOT/'report/history.csv'
    with dest.open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(['contrast','measure','mean','lo95','hi95',*[s for r,s in orders]])
        for j,(k,v) in enumerate(diff.items()):
            for i,name in enumerate(KEYS):
                row=[v[:,:,i].mean(),*ci[j*len(KEYS)+i],*v[:,:,i].mean(1)]
                writer.writerow([k,name,*row])
                if name in ('Rebind','conflict','Rebind_minus_Seen','C','H','Seen') and (j<3 or name=='Rebind'):
                    print(k,name,np.array(row).round(3))
    # Preserve all four conditions in each included order.
    print('excluding order 03, with rotations still equally weighted')
    for k in ('prior_341','prior_405','suffix_405'):
        v=diff[k][:,:,1].mean(1)
        print(k,(v[0]+v[2:].mean())/2)


if __name__ == '__main__':
    main()
