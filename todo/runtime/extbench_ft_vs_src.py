"""Fine-tuned minus its own pretrained source, now that all 8 sources exist."""
import json, sys
d = json.load(open(sys.argv[1], encoding='utf-8'))
M, TASKS = d['models'], d['tasks']
LIVE = [t for t in TASKS if t != 'commonsense_qa']
def v(k,t): return (M.get(k) or {}).get(t,{}).get('value')

for pfx, label in (('vt','VarTrace'), ('ig','iGSM')):
    print('=== %s: fine-tuned minus its own pretrained source (points), mean over the 4 cells per scale' % label)
    print('%-7s' % 'scale', ' '.join('%7s' % t[:7] for t in LIVE), '   mean')
    for s in ('130m','300m','520m','1.2b'):
        acc = {t: [] for t in LIVE}
        n = 0
        for p in ('adamw','muon'):
            for f in ('adamw','muon'):
                k = '%s-%s-p%s-f%s' % (pfx,s,p,f); base = 'pre-%s-%s' % (p,s)
                if k not in M or base not in M: continue
                n += 1
                for t in LIVE:
                    a,b = v(k,t), v(base,t)
                    if a is not None and b is not None: acc[t].append(100*(a-b))
        if not n: continue
        row = []; allv = []
        for t in LIVE:
            if acc[t]:
                m = sum(acc[t])/len(acc[t]); row.append('%+7.1f' % m); allv.append(m)
            else: row.append('%7s' % '--')
        print('%-7s' % ('%s (n=%d)'%(s,n)), ' '.join(row), ' %+6.1f' % (sum(allv)/len(allv)))
    print()
