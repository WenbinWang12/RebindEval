"""Panel-1 analysis over the 36 collected models."""
import json, sys, itertools, math

d = json.load(open(sys.argv[1], encoding='utf-8'))
M, TASKS, CH = d['models'], d['tasks'], d['chance']

def val(k, t):
    return (M.get(k) or {}).get(t, {}).get('value')
def se(k, t):
    r = (M.get(k) or {}).get(t, {})
    s = r.get('stderr')
    return s

print('=' * 78)
print('1. WHICH TASKS CARRY INFORMATION  (mean over 36 models vs chance)')
print('=' * 78)
live = []
for t in TASKS:
    vs = [val(k, t) for k in M if val(k, t) is not None]
    if not vs: continue
    mean = sum(vs) / len(vs)
    lo, hi = min(vs), max(vs)
    margin = mean - CH[t]
    tag = 'CHANCE' if margin < 0.03 else ('narrow' if hi - lo < 0.08 else 'ok')
    if tag != 'CHANCE': live.append(t)
    print('  %-16s mean %.3f  chance %.3f  margin %+.3f  range %.3f-%.3f  %s'
          % (t, mean, CH[t], margin, lo, hi, tag))

print()
print('=' * 78)
print('2. CORRELATION ACROSS TASKS  (does the panel separate memory from reasoning?)')
print('=' * 78)
keys = sorted(M)
def pearson(a, b):
    n = len(a)
    ma, mb = sum(a)/n, sum(b)/n
    va = sum((x-ma)**2 for x in a); vb = sum((x-mb)**2 for x in b)
    if va <= 0 or vb <= 0: return float('nan')
    return sum((x-ma)*(y-mb) for x, y in zip(a, b)) / math.sqrt(va*vb)

pairs = []
for t1, t2 in itertools.combinations(live, 2):
    a = [val(k, t1) for k in keys if val(k, t1) is not None and val(k, t2) is not None]
    b = [val(k, t2) for k in keys if val(k, t1) is not None and val(k, t2) is not None]
    if len(a) < 10: continue
    r = pearson(a, b)
    if not math.isnan(r): pairs.append((r, t1, t2))
pairs.sort(reverse=True)
if pairs:
    rs = [p[0] for p in pairs]
    print('  live tasks: %d, pairs: %d' % (len(live), len(pairs)))
    print('  mean |r| = %.2f   pairs above 0.70: %d of %d'
          % (sum(abs(r) for r in rs)/len(rs), sum(1 for r in rs if r > 0.70), len(rs)))
    print('  highest:', ', '.join('%s-%s %.2f' % (t1, t2, r) for r, t1, t2 in pairs[:3]))
    print('  lowest :', ', '.join('%s-%s %.2f' % (t1, t2, r) for r, t1, t2 in pairs[-3:]))

print()
print('=' * 78)
print('3. iGSM 1.2B: MATCHED vs MISMATCHED optimizer (the consistency pattern)')
print('=' * 78)
for pfx in ('ig', 'vt'):
    for s in ('130m', '300m', '520m', '1.2b'):
        rows = {}
        for p in ('adamw', 'muon'):
            for f in ('adamw', 'muon'):
                k = '%s-%s-p%s-f%s' % (pfx, s, p, f)
                vs = [val(k, t) for t in live if val(k, t) is not None]
                if vs: rows[(p, f)] = sum(vs)/len(vs)
        if len(rows) < 4: continue
        matched = (rows[('adamw','adamw')] + rows[('muon','muon')]) / 2
        mismatch = (rows[('adamw','muon')] + rows[('muon','adamw')]) / 2
        print('  %s %-5s  A/A %.3f  A/M %.3f  M/A %.3f  M/M %.3f   matched %.3f  mismatched %.3f  diff %+.3f'
              % (pfx, s, rows[('adamw','adamw')], rows[('adamw','muon')],
                 rows[('muon','adamw')], rows[('muon','muon')],
                 matched, mismatch, matched - mismatch))

print()
print('=' * 78)
print('4. MUON minus ADAMW FINE-TUNED, same source: how many exceed their own 95% CI')
print('=' * 78)
tot = res = 0
bytask = {t: [] for t in live}
for pfx in ('vt', 'ig'):
    for s in ('130m', '300m', '520m', '1.2b'):
        for p in ('adamw', 'muon'):
            km, ka = '%s-%s-p%s-fmuon' % (pfx, s, p), '%s-%s-p%s-fadamw' % (pfx, s, p)
            if km not in M or ka not in M: continue
            for t in live:
                a, b = val(km, t), val(ka, t)
                sa, sb = se(km, t), se(ka, t)
                if a is None or b is None: continue
                tot += 1
                bytask[t].append(100*(a-b))
                if sa and sb:
                    ci = 1.96 * math.sqrt(sa**2 + sb**2)
                    if abs(a-b) > ci: res += 1
print('  %d of %d differences exceed their own 95%% interval (%.0f%%)'
      % (res, tot, 100*res/tot if tot else 0))

# A sign test excludes exact zero differences. Keeping ties in the denominator
# would understate the null variance and is not the standard sign-test rule.
vt_diffs = []
for s in ('130m', '300m', '520m', '1.2b'):
    for p in ('adamw', 'muon'):
        km, ka = 'vt-%s-p%s-fmuon' % (s, p), 'vt-%s-p%s-fadamw' % (s, p)
        if km not in M or ka not in M:
            continue
        for t in live:
            a, b = val(km, t), val(ka, t)
            if a is not None and b is not None:
                vt_diffs.append(a - b)
neg = sum(d < 0 for d in vt_diffs)
pos = sum(d > 0 for d in vt_diffs)
ties = sum(d == 0 for d in vt_diffs)
n_sign = neg + pos
z_sign = (neg - n_sign / 2) / math.sqrt(n_sign / 4) if n_sign else float('nan')
print('  VarTrace sign test: %d negative, %d positive, %d ties; n=%d, z=%+.2f'
      % (neg, pos, ties, n_sign, z_sign))
for scope, flt in (('VarTrace only', 'vt'), ('iGSM only', 'ig')):
    t2 = r2 = 0
    for s in ('130m', '300m', '520m', '1.2b'):
        for p in ('adamw', 'muon'):
            km, ka = '%s-%s-p%s-fmuon' % (flt, s, p), '%s-%s-p%s-fadamw' % (flt, s, p)
            if km not in M or ka not in M: continue
            for t in live:
                a, b = val(km, t), val(ka, t); sa, sb = se(km, t), se(ka, t)
                if a is None or b is None or not sa or not sb: continue
                t2 += 1
                if abs(a-b) > 1.96*math.sqrt(sa**2+sb**2): r2 += 1
    print('    %-14s %d of %d (%.0f%%)' % (scope, r2, t2, 100*r2/t2 if t2 else 0))
print('  per-task mean over all cells (points):')
for t in live:
    v = bytask[t]
    if v: print('    %-16s %+.2f   (range %+.1f to %+.1f)' % (t, sum(v)/len(v), min(v), max(v)))
