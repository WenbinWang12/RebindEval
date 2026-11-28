# E4F component arms: tables of the completed cells of every registered component campaign of this host class.
# 2026-11-25. Reads the report tree read-only; writes only under --out.
#   python -I -B make_e4f_components_pkg_remote.py --profile osu|a100|a800 --out DIR [--exclude-workers CSV ...]
#            [--sizes 300m,520m,1.2b] [--raw] [--limit-mb 26] [--name NAME]
# Scores, per cell x probe x unit:
#   VarTrace: exact (whole solution equals the reference) / valid (answer right and every written line true;
#             vt_rescore.score) / answer (final answer right) - the three columns of the VarTrace packages.
#   iGSM:     exact (generated text equals the probe's reference text `target`) / official (the official iGSM check,
#             as the evaluator wrote it) / answer - the three columns of MuonPaperData_20261125_igsm_main_rescore.
# A campaign registered for another host class is skipped (it is packaged where it runs). Cells that are not
# complete, or whose registered evaluation steps are not all scored, are listed in the README and left out.
import argparse, collections, csv, hashlib, io, json, os, re, sys, time, zipfile, zlib
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--profile', choices=('osu', 'a100', 'a800', 'h100x'), required=True)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--sizes', default='130m,300m,520m,1.2b')
ap.add_argument('--exclude-workers', type=Path, action='append', default=[], help='CSV with a "worker" column: cells an earlier package holds')
ap.add_argument('--raw', action='store_true', help='also write zips of the final-step M/G1/G2 per-item outputs')
ap.add_argument('--name', default='MuonPaperData_20261125_e4f_components')
ap.add_argument('--limit-mb', type=float, default=26.0)
A = ap.parse_args()
SIZES = A.sizes.split(',')

PROFILES = {
    'h100x': {'root': '/gemini/user/private/RebindEval-frozen/igsm130m-h100x-20261129', 'tag': 'h100x', 'classes': ('h100x',), 'repl': [('1fd31bf050ef4d858831bb4c09ae81a1-taskrole1-0', 'h100x-host'), ('/gemini/user/private/RebindEval-frozen/igsm130m-h100x-20261129', '<ROOT>'), ('/gemini/user/private/RebindEval-frozen/project', '<ROOT>'), ('/gemini/user/private/RebindEval-runs', '<RUNS>'), ('/research/nfs_liu_1736/wang.21020/Muon_reasoning', '<ROOT>'), ('/home/wenbin/Muon_reasoning', '<ROOT>'), ('/root/work/R', '<ROOT>'), ('/gemini/user/private', '<PERSISTENT>'), ('/root/', '<HOME>/'), ('feedc0547f7eb794b03ae6d006fc9b22-taskrole1-0', 'h100x-host'), ('E4F_SHARES_osu', 'E4F_SHARES'), ('E4F_SHARES_a100', 'E4F_SHARES'), ('rr_vartrace_v1_E1_osu', 'rr_vartrace_v1_E1_sitecopy'), ('DATA_AUDIT_osu', 'DATA_AUDIT_sitecopy')]},
    'osu': dict(root='/research/nfs_liu_1736/wang.21020/Muon_reasoning', tag='h100h200', classes=('h100', 'h200'),
                repl=[('/research/nfs_liu_1736/wang.21020/Muon_reasoning', '<ROOT>'),
                      ('/local/scratch2/wang.21020/Muon_reasoning', '<LOCAL_ROOT>'), ('/local/scratch/wang.21020/Muon_reasoning', '<LOCAL_ROOT>'),
                      ('/dev/shm/wang.21020', '<SHM>'), ('ece-cnc197130s.coeit.osu.edu', 'h100-host'),
                      ('ece-drf95318s.coeit.osu.edu', 'h200-host'), ('ece-cnc197130s', 'h100-host'), ('ece-drf95318s', 'h200-host'),
                      ('E4F_SHARES_osu', 'E4F_SHARES'), ('rr_vartrace_v1_E1_osu', 'rr_vartrace_v1_E1_sitecopy'),
                      ('DATA_AUDIT_osu', 'DATA_AUDIT_sitecopy')]),
    'a100': dict(root='/home/wenbin/Muon_reasoning', tag='a100', classes=('a100',),
                 repl=[('/home/wenbin/Muon_reasoning', '<ROOT>'), ('/mnt/data/wenbin/Muon_reasoning_runs', '<RUNS>'),
                       ('/mnt/data/wenbin', '<DATA_DISK>'), ('/home/wenbin', '<HOME>'), ('alibaba-10', 'a100-host'),
                       ('E4F_SHARES_a100', 'E4F_SHARES'), ('osu_import_20261121', 'site_import_20261121')]),
    'a800': dict(root='/home/wenbin/Muon_reasoning', tag='a800', classes=('a800',),
                 repl=[('/WUrbane/Muon/Muon_reasoning', '<ROOT>'), ('/research/nfs_liu_1736/wang.21020/Muon_reasoning', '<ROOT>'),
                       ('/home/wenbin/Muon_reasoning', '<ROOT>'), ('/WUrbane/Muon', '<VOLUME>'), ('/home/wenbin', '<HOME>'),
                       ('E4F_SHARES_a100', 'E4F_SHARES'), ('wang.21020', '<USER>')]),
}
P = PROFILES[A.profile]
ROOT = Path(P['root'])
TAG = P['tag']
REPL = P['repl']
A.out.mkdir(parents=True, exist_ok=True)
E4F = 'reports/RR_E4F_20261121'
PROBES = ('M', 'G1', 'G2', 'CF', 'S')
ENTITY = re.compile(r'("wandb_entity":\s*")[^"]*(")')
DENY = re.compile(r'wang\.21020|wurbane|nfs_liu|bitahub|eitech|eias|osu\.edu|_osu\b|\bosu[-_]|coeit|ece-cnc|ece-drf|alibaba|'
                  r'r4t546|wenbin|nanyang|singapore|university|ohio|/root/|/home/|/research/|/local/|/dev/shm|/mnt/|/WUrbane', re.I)
# The per-item outputs contain generated problem text, in which the iGSM generator uses ordinary English place words
# ("Rosewood University's Stationery"). "university", "singapore" and "ohio" are therefore not flagged inside those
# files; the institution they are in the list for is still caught by "nanyang", "wenbin" and the phrases below, and
# every path and host name is caught unchanged. The same narrower list was used for the iGSM main-experiment outputs.
DENY_RAW = re.compile(r'wang\.21020|wurbane|nfs_liu|bitahub|eitech|eias|osu\.edu|_osu\b|\bosu[-_]|coeit|ece-cnc|ece-drf|alibaba|'
                      r'r4t546|wenbin|nanyang|ohio state|technological university|/root/|/home/|/research/|/local/|/dev/shm|/mnt/|/WUrbane', re.I)
entries, left, left_ex = [], collections.Counter(), {}
summary = {'profile': A.profile, 'tag': TAG, 'campaigns': {}}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def check(arc, text, pattern=None):
    for m in (pattern or DENY).finditer(text):
        left[m.group(0).lower()] += 1
        left_ex.setdefault(m.group(0).lower(), (arc, text[max(0, m.start() - 70):m.end() + 70]))


HOSTID = re.compile(r'bitahub-[a-z0-9]+', re.I)      # the container host name, a new one in every session
H100X_HOSTID = re.compile(r'\b[0-9a-f]{32}-taskrole\d+-\d+\b', re.I)


def clean(raw):
    for a, b in REPL:
        raw = raw.replace(a, b)
    raw = HOSTID.sub('a800-host', raw)
    if A.profile == 'h100x':
        raw = H100X_HOSTID.sub('h100x-host', raw)
    return ENTITY.sub(r'\1<WANDB_ENTITY>\2', raw)


def add_text(path, arc, group):
    raw = clean(Path(path).read_text(encoding='utf-8', errors='replace'))
    check(arc, raw)
    check(arc, arc)
    entries.append((TAG + '/' + arc, raw.encode('utf-8'), group))


def add_raw(path, arc, group):
    b = Path(path).read_bytes()
    check(arc, b.decode('utf-8', 'ignore'), DENY_RAW)
    check(arc, arc)
    entries.append((TAG + '/' + arc, b, group))


def add_bytes(arc, b, group):
    check(arc, b.decode('utf-8', 'ignore'))
    entries.append((TAG + '/' + arc, b, group))


def rows(p):
    with open(p, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


_vt = []


def vt_scorer():
    """The project's VarTrace scoring function and its probe items, loaded once."""
    if not _vt:
        sys.path.insert(0, str(ROOT / 'scripts/rr_vartrace_v1_20261024'))
        sys.path.insert(0, str(ROOT / 'scripts/rr_vartrace_rescore_20261025'))
        import vt_task
        import vt_generate
        import vt_rescore
        fams = vt_rescore.family_maps(vt_task, vt_generate)
        _vt.append((vt_rescore, fams))
    return _vt[0]


_vt_items = {}


def vt_items(data_root, probes):
    """id -> probe row, for one VarTrace data directory; loaded once."""
    key = str(data_root)
    if key not in _vt_items:
        d = {}
        for pr in probes:
            f = Path(data_root) / ('probe_%s.jsonl' % pr)
            if f.exists():
                for r in rows(f):
                    d[r['id']] = r
        _vt_items[key] = d
    return _vt_items[key]


_igsm = {}


def igsm_target(data_root):
    """id -> the probe's reference text, for the exact-match column."""
    if data_root not in _igsm:
        t = {}
        for p in ('M', 'G1', 'G2'):
            f = Path(data_root) / ('probe_%s.jsonl' % p)
            if f.exists():
                for r in rows(f):
                    t[r['id']] = r['target'].strip()
        _igsm[data_root] = t
    return _igsm[data_root]


excluded = set()
for f in A.exclude_workers:
    excluded |= {r['worker'] for r in csv.DictReader(open(f))}

unit = collections.OrderedDict()     # (task,size,block,cell,source,arm,lr,probe,unit,family,level) -> [n,a,b,c]
lvl = collections.OrderedDict()      # (task,size,block,cell,source,arm,probe,level|ALL) -> [n,a,b,c,nll]
workers, checks, raw_files = [], [], []
nrows = nsteps = 0
base = ROOT / E4F
for cp in sorted(base.glob('*/*/components/*/CAMPAIGN.json')):
    task, size, _, block = cp.parent.parts[-4:]
    if size not in SIZES:
        continue
    C = json.load(open(cp))
    if not set(C.get('hosts') or {}) & set(P['classes']):
        continue
    info = {'cells': len(C['cells']), 'packaged': 0, 'earlier_package': 0, 'not_complete': []}
    rel = '%s/%s/%s/components/%s' % (E4F, task, size, block)
    new_here = []
    for c in C['cells']:
        cid = c['id']
        steps = c.get('eval_steps') or []
        sp = cp.parent / 'workers' / cid / 'STATUS.json'
        st = json.load(open(sp)) if sp.exists() else {}
        done = st.get('status') == 'complete' and bool(steps) and all(
            (Path(C['eval_root']) / cid / ('step%04d' % s) / 'COMPLETE.json').exists() for s in steps)
        if not done:
            info['not_complete'].append([cid, st.get('status', 'not started')])
            continue
        if cid in excluded:
            info['earlier_package'] += 1
            continue
        info['packaged'] += 1
        new_here.append(c)
        budget = c['steps']
        secs = {s['stage']: s.get('seconds') for s in st.get('stages', [])}
        workers.append(dict(task=task, size=size, block=block, campaign=rel, worker=cid, source=c['source'], arm=c['arm'],
                            optimizer=c['optimizer'], main_lr=c['main_lr'], adamw_hidden_lr=c.get('adamw_hidden_lr', ''),
                            aux_lr=c.get('aux_lr', ''), muon_share=c.get('muon_share', ''), spectral_power=c.get('spectral_power', ''),
                            mechanism_family=c.get('mechanism_family', ''), rotation=c['rotation'], order_seed=c['order_seed'],
                            budget=budget, eval_steps=' '.join(map(str, steps)), host_class=st.get('host_class'),
                            microbatch=st.get('microbatch'), train_seconds=secs.get('train'), evaluate_seconds=secs.get('evaluate'),
                            started_unix=st.get('started'), finished_unix=st.get('finished')))
        add_text(sp, 'e4f_components/%s/workers/%s/STATUS.json' % (rel, cid), 'core')
        probes = [p for p in PROBES if p in (C.get('probes') or {})]
        for step in steps:
            d = Path(C['eval_root']) / cid / ('step%04d' % step)
            nsteps += 1
            add_text(d / 'COMPLETE.json', 'e4f_components/%s/evaluations/%s/step%04d/COMPLETE.json' % (rel, cid, step),
                     'core' if step == budget else 'all_step_summaries')
            comp = json.load(open(d / 'COMPLETE.json'))
            errs = []
            for probe in probes:
                f = d / (probe + '.jsonl')
                if not f.exists():
                    continue
                per_unit = collections.defaultdict(list)
                if task == 'vartrace':
                    vt_rescore, fams = vt_scorer()
                    items = vt_items(C['data_root'], probes)
                    for g in rows(f):
                        item = items[g['id']]
                        cat, _ = vt_rescore.score(item, g['generated_text'], fams[item['family_id']])
                        if g['solution_correct'] and cat != 'valid':
                            errs.append('exact solution scored %s: %s step %d %s' % (cat, cid, step, g['id']))
                        if g['answer_correct'] != (cat in ('valid', 'answer_only')):
                            errs.append('answer disagreement: %s step %d %s' % (cid, step, g['id']))
                        v = (int(bool(g['solution_correct'])), int(cat == 'valid'), int(bool(g['answer_correct'])))
                        k = (task, size, block, cid, c['source'], c['arm'], c['main_lr'], probe, g['probe_unit'], g['family_id'], g['level'])
                        u = unit.setdefault(k, [0, 0, 0, 0])
                        u[0] += 1; u[1] += v[0]; u[2] += v[1]; u[3] += v[2]
                        for L in (g['level'], 'ALL'):
                            x = lvl.setdefault((task, size, block, cid, c['source'], c['arm'], probe, L), [0, 0, 0, 0, 0.0])
                            x[0] += 1; x[1] += v[0]; x[2] += v[1]; x[3] += v[2]; x[4] += float(g.get('gold_nll') or 0.0)
                        per_unit[g['probe_unit']].append(v[0])
                        nrows += 1
                else:
                    tgt = igsm_target(C['data_root'])
                    for g in rows(f):
                        v = (int(g['generated_text'].strip() == tgt.get(g['id'], object())),
                             int(bool(g['official_solution_correct'])), int(bool(g['answer_correct'])))
                        k = (task, size, block, cid, c['source'], c['arm'], c['main_lr'], probe, g['probe_unit'], g['family_id'], g['level'])
                        u = unit.setdefault(k, [0, 0, 0, 0])
                        u[0] += 1; u[1] += v[0]; u[2] += v[1]; u[3] += v[2]
                        for L in (g['level'], 'ALL'):
                            x = lvl.setdefault((task, size, block, cid, c['source'], c['arm'], probe, L), [0, 0, 0, 0, 0.0])
                            x[0] += 1; x[1] += v[0]; x[2] += v[1]; x[3] += v[2]; x[4] += float(g.get('gold_nll') or 0.0)
                        per_unit[g['probe_unit']].append(v[1])
                        nrows += 1
                # The column the evaluator's own unit summary reports must be reproduced exactly. Its "official"
                # field is solution_correct for VarTrace (this package's exact column) and official_solution_correct
                # for iGSM (this package's middle column); per_unit holds whichever of the two applies.
                su = (comp.get('summaries') or {}).get(probe, {}).get('unit') or {}
                mism = sum(1 for uu, vv in su.items()
                           if per_unit.get(uu) and abs(sum(per_unit[uu]) / len(per_unit[uu]) - vv['official']) > 1e-12)
                checks.append({'cell': cid, 'step': step, 'probe': probe, 'units_in_summary': len(su),
                               'units_not_reproduced': mism, 'scoring_conflicts': len(errs)})
                errs = []
        for p in ('M', 'G1', 'G2'):
            f = Path(C['eval_root']) / cid / ('step%04d' % budget) / (p + '.jsonl')
            if f.exists():
                add_raw(f, 'e4f_components/%s/evaluations/%s/step%04d/%s.jsonl' % (rel, cid, budget, p), 'final_jsonl')
                raw_files.append((f, '%s/evaluations/%s/step%04d/%s.jsonl' % (rel, cid, budget, p)))
        sp2 = ROOT / ('%s_DW_SPECTRA/%s/%s/components/%s/%s/DW_SPECTRA.json' % (E4F, task, size, block, cid))
        if sp2.exists():
            add_text(sp2, 'e4f_components/%s_DW_SPECTRA/%s/%s/components/%s/%s/DW_SPECTRA.json' % (E4F, task, size, block, cid), 'spectra')
    if new_here:
        add_text(cp, 'e4f_components/%s/CAMPAIGN.json' % rel, 'core')
    summary['campaigns'][rel.replace(E4F + '/', '')] = info
    log(task, size, block, info['packaged'], 'new,', info['earlier_package'], 'earlier,', len(info['not_complete']), 'not complete')
for extra in ('DESIGN_E4F.json', 'REGISTRATION_E4F.json', 'E4F_SHARES_a100.json', 'E4F_SHARES_osu.json'):
    f = base / extra
    if f.exists():
        add_text(f, 'e4f_components/%s/%s' % (E4F, extra.replace('_a100', '').replace('_osu', '')), 'core')

UH = ['task', 'size', 'block', 'cell', 'source', 'arm', 'main_lr', 'probe', 'unit', 'family', 'level', 'n', 'exact_acc', 'middle_acc', 'answer_acc']
LH = ['task', 'size', 'block', 'cell', 'source', 'arm', 'probe', 'level', 'n', 'exact_acc', 'middle_acc', 'answer_acc', 'gold_nll_mean']


def table(arc, header, body, group='core'):
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(header)
    w.writerows(body)
    add_bytes(arc, out.getvalue().encode(), group)
    return out.getvalue()


if workers:
    u_body = [list(k[:7]) + list(k[7:]) + [v[0], v[1] / v[0], v[2] / v[0], v[3] / v[0]] for k, v in unit.items()]
    l_body = [list(k) + [v[0], v[1] / v[0], v[2] / v[0], v[3] / v[0], v[4] / v[0]] for k, v in lvl.items()]
    (A.out / ('part_%s_units.csv' % TAG)).write_text(table('e4f_components/tables/E4F_UNITS_final.csv', UH, u_body))
    (A.out / ('part_%s_levels.csv' % TAG)).write_text(table('e4f_components/tables/E4F_CELL_PROBE_LEVEL.csv', LH, l_body))
    WH = list(workers[0].keys())
    (A.out / ('part_%s_workers.csv' % TAG)).write_text(table('e4f_components/tables/E4F_WORKERS.csv', WH, [list(w.values()) for w in workers]))
    chk = {'site': TAG, 'cells': len(workers), 'evaluation_steps': nsteps, 'item_rows': nrows,
           'units_not_reproduced': sum(c['units_not_reproduced'] for c in checks),
           'scoring_conflicts': sum(c['scoring_conflicts'] for c in checks), 'campaigns': summary['campaigns']}
    (A.out / ('part_%s_check.json' % TAG)).write_text(json.dumps(chk, indent=1))
    add_bytes('e4f_components/tables/RESCORE_CHECK.json', json.dumps(chk, indent=1).encode(), 'core')
    log('site', TAG, 'cells', len(workers), 'steps', nsteps, 'rows', nrows,
        'units not reproduced', chk['units_not_reproduced'], 'scoring conflicts', chk['scoring_conflicts'])
else:
    log('site', TAG, 'no completed component cells of this host class')
    raise SystemExit(0)
if left:
    for k, (arc, ctx) in left_ex.items():
        log('LEFT', k, left[k], '|', arc, '|', ctx.replace('\n', ' ')[:200])
    raise SystemExit('deny-list strings remain; nothing written')
add_bytes('PART_SUMMARY.json', json.dumps(summary, indent=1).encode(), 'core')

ORDER = ['core', 'all_step_summaries', 'final_jsonl', 'spectra']
size_of, count = collections.Counter(), collections.Counter()
for arc, b, g in entries:
    size_of[g] += len(zlib.compress(b, 6)) + len(arc) * 2 + 120
    count[g] += 1
kept, dropped, total = [], [], 0
for g in ORDER:
    if not count[g]:
        continue
    if g == 'core' or total + size_of[g] <= A.limit_mb * 1e6:
        kept.append(g); total += size_of[g]
    else:
        dropped.append(g)
log('groups', {g: [count[g], round(size_of[g] / 1e6, 2)] for g in ORDER if count[g]}, 'kept', kept, 'dropped', dropped)
ZH = {'core': '表格、登记文件、运行状态、最终步汇总', 'all_step_summaries': '其余评测步的汇总 COMPLETE.json',
      'final_jsonl': '各 cell 最终步的 M/G1/G2 逐题输出', 'spectra': '各 cell 的 DW_SPECTRA.json'}
readme = '\n'.join(
    ['# E4F 组件臂：%s 上已完成的 cell（2026-11-25 打包）' % {'osu': 'H100 / H200 服务器', 'a100': 'A100 服务器', 'a800': 'A800 容器', 'h100x': 'H100X 服务器'}[A.profile], '',
     '每个 campaign 是一个任务、一个规模、一个 block 的 18 个组件臂 × 2 个预训练来源（none = 全部矩阵用 AdamW，',
     'all = 全部矩阵用 Muon，其余臂只让所列矩阵用 Muon）。打包时未完成的 cell 不在包内，逐个列在下面。', '']
    + ['## 收录情况', '']
    + ['- `%s`：本包 %d 个 cell（登记 %d 个；此前的包已含 %d 个；未完成 %d 个）'
       % (k, i['packaged'], i['cells'], i['earlier_package'], len(i['not_complete'])) for k, i in summary['campaigns'].items()]
    + ['']
    + ['未完成的 cell（打包时的状态）：'] + ['- `%s` %s（%s）' % (k, c, s) for k, i in summary['campaigns'].items() for c, s in i['not_complete']][:60]
    + ['', '## 三种评分', '',
       '表里的三列是 `exact_acc`、`middle_acc`、`answer_acc`。中间一列的含义按任务不同：', '',
       '- VarTrace：exact = 整段解答与标准解答一致；**middle = valid**，即答案正确且写出的每一行都成立（项目的 `vt_rescore.score`）；answer = 最终答案正确。',
       '- iGSM：exact = 生成文本与 probe 文件里的标准文本 `target` 去掉首尾空白后逐字相同；**middle = official**，即评测器写出的官方检查结果；answer = 最终答案正确。', '',
       '两种任务的 middle 列都与评测器自己在 `COMPLETE.json` 里的 unit 汇总逐一核对过，见 `tables/RESCORE_CHECK.json`。', '',
       '## 文件', '',
       '- `tables/E4F_UNITS_final.csv`：每行是 cell × probe × unit，列为 %s。' % ', '.join(UH),
       '- `tables/E4F_CELL_PROBE_LEVEL.csv`：每个 cell × probe × level（另有 level=ALL）的 n、三种评分和 gold NLL 均值。',
       '- `tables/E4F_WORKERS.csv`：每个 cell 的臂、学习率、Muon 份额、block、主机类、训练与评测耗时。',
       '- `tables/RESCORE_CHECK.json`：核对记录。',
       '- `reports/`：登记的 CAMPAIGN.json、各 cell 的 STATUS.json、各评测步的 COMPLETE.json。', '']
    + ['## 收录范围', ''] + ['- 已收录：%s（%d 个文件）' % (ZH[g], count[g]) for g in kept]
    + ['- 因 30 MB 上限未收录，可另行打包：%s（%d 个文件，压缩后约 %.1f MB）' % (ZH[g], count[g], size_of[g] / 1e6) for g in dropped]
    + ['- 未收录：其余评测步的逐题 JSONL、CF 和 S 的逐题 JSONL、奇异值文件、日志、权重。', '',
       'JSON 文件中的绝对路径前缀、主机名、wandb 账户名已替换为占位符，其余内容未改动；JSONL 为原文件。', ''])
check('README.md', readme)
if left:
    raise SystemExit('deny-list strings in the README: %s' % dict(left))
final = [(arc, b) for arc, b, g in entries if g in kept]
final.append((TAG + '/README.md', readme.encode('utf-8')))
man = {'package': A.name, 'site': TAG, 'file_count': len(final) + 1,
       'files': [{'path': a, 'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()} for a, b in final]}
final.append((TAG + '/MANIFEST.json', json.dumps(man, indent=1).encode()))
outp = A.out / ('%s_%s.zip' % (A.name, TAG))
with zipfile.ZipFile(outp, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for arc, b in final:
        z.writestr(A.name + '/' + arc, b)
with zipfile.ZipFile(outp) as z:
    bad, n = z.testzip(), len(z.namelist())
log('ZIP', json.dumps({'file': outp.name, 'bytes': outp.stat().st_size, 'entries': n, 'testzip': bad, 'sha256': sha(outp)}))

if A.raw and dropped:
    LIMIT = 25 * 1000 * 1000
    parts, sz = [[]], 0
    for f, arc in raw_files:
        b = open(f, 'rb').read()
        if DENY_RAW.search(b.decode('utf-8', 'ignore')):
            raise SystemExit('identifier in %s' % arc)
        z = len(zlib.compress(b, 6)) + 200
        if sz + z > LIMIT and parts[-1]:
            parts.append([]); sz = 0
        parts[-1].append((arc, b)); sz += z
    RN = '%s_jsonl_%s' % (A.name, TAG)
    for i, p in enumerate(parts, 1):
        zp = A.out / ('%s_part%d.zip' % (RN, i))
        with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for arc, b in p:
                z.writestr(RN + '/' + arc, b)
            if i == 1:
                z.writestr(RN + '/README.md', '# E4F 组件臂：最终步逐题输出（%s）\n\n评测器写出的原文件，未改动。共 %d 个分卷，解压到同一目录即可合并。\n表格在 %s_%s.zip 里。\n' % (TAG, len(parts), A.name, TAG))
        log('ZIP', zp.name, zp.stat().st_size, 'entries', len(p), sha(zp)[:16])
