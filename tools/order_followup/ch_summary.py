"""Read-only summary of the completed OSU VarTrace grid and matched update trials."""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import numpy as np

from . import target_report as paired


def save(dest, rows):
    with dest.open('w', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def extended(d):
    return dict(d, H_specific=d['H']-d['neutral_H'],
                valid_interaction=d['valid_conflict']-d['valid_aligned'],
                choice_interaction=d['choose_unready_conflict']-d['choose_unready_aligned'])


def compact(x):
    return {k:x[k] for k in ('C','H','conflict','aligned','neutral_C','neutral_H')}


def summarize(src, out):
    out.mkdir(exist_ok=True,parents=True)
    grid=defaultdict(dict)
    branches=[]
    single=[]
    checks=[]
    times=[]
    with tarfile.open(src) as archive:
        def read(n):
            content=archive.extractfile(n).read()
            return json.loads(gzip.decompress(content) if n.endswith('.gz') else content)
        plan=read('plan.json')
        digest=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
        for task in ('A','B'):
            for key,e in sorted(plan['spec'][task].items()):
                d=task+'/'+key+'/'
                done=read(d+'done.json')
                assert done['meta']['plan']==digest(plan) and done['meta']['key']==key and done['meta']['experiment']==e
                times.append(done['end'])
                p=done['result'] if task=='A' else done['result']['final']
                g=read(d+'final.json.gz')['grid']
                assert len(g['rows'])==2048 and p['pooled']==g['pooled'] and p['by_family']==g['by_family']
                assert len(p['by_family'])==16
                r,s,m,a=[e[k] for k in ('rotation','seed','mirror','arm')]
                grid[task,r,s][a,m]=p['by_family']
                if task=='A':
                    continue
                assert p['step']==682
                fork=read(d+'fork.json.gz')
                for name in ('fork','adamw','muon','no_ns'):
                    result=read(d+name+'.json.gz')
                    metrics=result['metrics']
                    assert metrics[:341]==fork['metrics'] and len(metrics)==(341 if name=='fork' else 405)
                    assert all(x['arm']==name for x in metrics[341:])
                    assert len(result['grid']['rows'])==256 and len(result['transfer']['predictions'])==512
                    assert result['transfer']['macro']==done['result'][name]['transfer']
                    transfer=result['transfer']['macro']
                    if name=='no_ns':
                        assert all(x['audit']['unmatched_zero_directions']==0 for x in metrics[341:])
                    branches.append(dict(key=key,rotation=r,seed=s,mirror=m,parent=a,arm=name,
                                         train_M=result['monitor'],**compact(result['grid']['pooled']),
                                         **{z:100*transfer[z]['valid'] for z in ('seen','rebind','rebind_minus_seen')},
                                         answer_rebind=100*transfer['rebind']['answer'],
                                         max_norm_error=max([x['audit']['max_norm_rel_error'] for x in metrics[341:]] or [0]) if name=='no_ns' else None))
                for step in plan['spec']['post_steps']:
                    q=read(d+f'probe-{step}.json.gz')
                    assert q['step']==step and len(q['points'])==12
                    for name,pt in q['points'].items():
                        t=pt['audit']
                        assert t['restored_exactly'] and t['matrices']==224 and not t['unmatched_zero_directions']
                        checks.append(t)
                        met=pt['result']
                        single.append(dict(key=key,rotation=r,seed=s,mirror=m,parent=a,step=step,choice=name,
                                            train_M=met['train_M'],**compact(met['pooled'])))
    assert (len(grid),len(branches),len(single))==(6,64,768)
    print('ENDS',max(times),'native',max(max(x['adamw_max_abs_error'],x['muon_max_abs_error']) for x in checks))
    save(out/'branches.csv',branches)
    save(out/'single_steps.csv',single)
    save(out/'audit.csv',checks)
    metrics='C H conflict aligned H_specific H_minus_earlier neutral_H neutral_C choose_unready_conflict choose_unready_aligned choice_interaction valid_conflict valid_aligned valid_interaction answer_conflict'.split()
    means=[]
    raw=[]
    for task in ('A','B'):
        by_order=[]
        for t,r,s in sorted(grid):
            if t!=task:
                continue
            entries=grid[t,r,s]
            cube=np.array([[[[extended(entries[a,m][f])[k] for k in metrics]
                              for f in sorted(entries[a,m])] for m in (0,1)] for a in ('adamw','muon')]).mean(1)
            assert cube.shape==(2,16,len(metrics))
            by_order.append(cube)
            for name,vals in zip(('adamw','muon','muon_minus_adamw'),[cube[0],cube[1],cube[1]-cube[0]]):
                raw.append(dict(task=t,rotation=r,seed=s,arm=name,**dict(zip(metrics,vals.mean(0)))))
        c=np.array(by_order)
        dif=c[:,1]-c[:,0]
        bounds=paired._intervals(dif,legacy=task=='A')['family' if task=='A' else 'crossed']
        for j,k in enumerate(metrics):
            v=dif[:,:,j].mean(1)
            means.append(dict(task=task,metric=k,adamw=c[:,0,:,j].mean(),muon=c[:,1,:,j].mean(),
                              delta=v.mean(),lo95=bounds[j,0],hi95=bounds[j,1],
                              positive=(v>0).sum(),negative=(v<0).sum(),n=len(v)))
            print(task,k,*(round(float(i),4) for i in [v.mean(),*bounds[j]]))
    save(out/'endpoints.csv',means)
    save(out/'by_order.csv',raw)

    effects=[]
    for typ,rows,arm,contrasts,fields in [
        ('step',single,'choice',[('m_ns_m','m_id_m'),('m_ns_a','m_id_a'),('a_diag_a','a_id_a'),('m_ns_m','a_diag_a')],['C','H','conflict','train_M']),
        ('suffix',branches,'arm',[('muon','no_ns'),('muon','adamw')],['C','H','conflict','train_M','seen','rebind','rebind_minus_seen','answer_rebind'])]:
        for parent in ('both','adamw','muon'):
            for stage in (['all']+plan['spec']['post_steps'] if typ=='step' else ['405']):
                selected=[v for v in rows if (parent=='both' or v['parent']==parent) and
                          (typ=='suffix' or stage=='all' or v['step']==stage)]
                for i,j in contrasts:
                    pairs=defaultdict(dict)
                    for v in selected:
                        if v[arm] in (i,j):
                            pairs[v['key'],v.get('step')][v[arm]]=v
                    by_seed=defaultdict(list)
                    for w in pairs.values():
                        by_seed[w[i]['seed']].append([w[i][x]-w[j][x] for x in fields])
                    assert len(by_seed)==4
                    dif=np.array([np.mean(by_seed[seed],axis=0) for seed in sorted(by_seed)])
                    for col,name in enumerate(fields):
                        effects.append(dict(stage=typ,step=stage,parent=parent,first=i,second=j,metric=name,
                                            mean=dif[:,col].mean(),**{str(s):v for s,v in zip(sorted(by_seed),dif[:,col])}))
                    if i=='m_ns_m' and j=='m_id_m' and (stage=='all' or parent=='both') or typ=='suffix' and j=='no_ns':
                        print(typ,stage,parent,dif.mean(0).round(5))
    save(out/'effects.csv',effects)


if __name__=='__main__':
    summarize(Path(sys.argv[1]),Path(sys.argv[2]))
