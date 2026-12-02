"""Is the iGSM general-ability drop an optimizer effect or a learning-rate effect?"""
import json, sys, math

d = json.load(open(sys.argv[1], encoding='utf-8'))
M, TASKS, CH = d['models'], d['tasks'], d['chance']
LIVE = [t for t in TASKS if t != 'commonsense_qa']

LR = {
 'ig-300m-padamw-fadamw': 3e-4, 'ig-300m-padamw-fmuon': 1e-3,
 'ig-300m-pmuon-fadamw': 1e-5,  'ig-300m-pmuon-fmuon': 1e-4,
 'ig-520m-padamw-fadamw': 3e-5, 'ig-520m-padamw-fmuon': 1e-3,
 'ig-520m-pmuon-fadamw': 1e-5,  'ig-520m-pmuon-fmuon': 3e-4,
 'ig-1.2b-padamw-fadamw': 3e-5, 'ig-1.2b-padamw-fmuon': 1e-3,
 'ig-1.2b-pmuon-fadamw': 1e-5,  'ig-1.2b-pmuon-fmuon': 1e-4,
}

def mean_live(k):
    vs = [(M.get(k) or {}).get(t, {}).get('value') for t in LIVE]
    vs = [v for v in vs if v is not None]
    return sum(vs)/len(vs) if vs else None

print('iGSM cells: general-ability mean over the 11 live tasks, against fine-tuning LR')
print('%-24s %-6s %-8s %8s' % ('cell', 'opt', 'lr', 'mean'))
rows = []
for k in sorted(LR, key=lambda x: (x.split('-')[1], LR[x])):
    m = mean_live(k)
    if m is None: continue
    opt = 'muon' if k.endswith('fmuon') else 'adamw'
    rows.append((LR[k], m, opt, k))
    print('%-24s %-6s %-8.0e %8.3f' % (k, opt, LR[k], m))

print()
print('grouped by LR, ignoring which optimizer:')
bylr = {}
for lr, m, opt, k in rows: bylr.setdefault(lr, []).append(m)
for lr in sorted(bylr):
    v = bylr[lr]
    print('  lr %-8.0e  n=%d  mean %.3f  (%s)' % (lr, len(v), sum(v)/len(v),
          ', '.join('%.3f' % x for x in sorted(v))))

print()
print('grouped by optimizer, ignoring LR:')
byopt = {}
for lr, m, opt, k in rows: byopt.setdefault(opt, []).append(m)
for o in sorted(byopt):
    v = byopt[o]
    print('  %-6s n=%d  mean %.3f' % (o, len(v), sum(v)/len(v)))

def pearson(a, b):
    n=len(a); ma=sum(a)/n; mb=sum(b)/n
    va=sum((x-ma)**2 for x in a); vb=sum((y-mb)**2 for y in b)
    return sum((x-ma)*(y-mb) for x,y in zip(a,b))/math.sqrt(va*vb)

loglr = [math.log10(r[0]) for r in rows]
mm    = [r[1] for r in rows]
isM   = [1.0 if r[2]=='muon' else 0.0 for r in rows]
print()
print('  corr(log10 lr, general ability) = %+.2f   over %d iGSM cells' % (pearson(loglr, mm), len(rows)))
print('  corr(is-muon,  general ability) = %+.2f' % pearson(isM, mm))
print()
print('  the four cells at lr >= 3e-4 : mean %.3f' % (sum(m for lr,m,_,_ in rows if lr>=3e-4)/sum(1 for lr,_,_,_ in rows if lr>=3e-4)))
print('  the cells at lr <= 1e-4      : mean %.3f' % (sum(m for lr,m,_,_ in rows if lr<=1e-4)/sum(1 for lr,_,_,_ in rows if lr<=1e-4)))
print()
print('  Muon cells at low LR (1e-4): %s' % ', '.join('%s %.3f' % (k.split("-",1)[1], m) for lr,m,o,k in rows if o=='muon' and lr<=1e-4))
print('  AdamW cells at high LR(3e-4): %s' % ', '.join('%s %.3f' % (k.split("-",1)[1], m) for lr,m,o,k in rows if o=='adamw' and lr>=3e-4))
