"""A balanced crossover of GSM8K-derived families, with a uniform counterfactual."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re

if __package__:
    from . import mathdata
    from .frequency_parents import FAMILIES, NUMBER, parents
    from .matched_plan import RATES, REVISION
else:
    import mathdata
    from frequency_parents import FAMILIES, NUMBER, parents
    from matched_plan import RATES, REVISION

HERE = Path(__file__).resolve().parent
TIERS = (1280, 64, 16, 4)
SEEDS = (20261223, 20261224, 20261225)
SIDES = ('original', 'swapped', 'new_original', 'new_swapped')
ARMS = ('adamw', 'muon')
CONDITIONS = ('r0', 'r1', 'r2', 'r3', 'uniform')
JOBS = [dict(name=f'{cond}_{seed}_{arm}', first='ABCDE'[idx], seed=seed, mode='matched',
             smoke=False, lr=RATES[arm], optimizer=arm)
        for seed in SEEDS for idx, cond in enumerate(CONDITIONS) for arm in ARMS]
WORD = re.compile('[a-zA-Z]+')
INPUTS = {
    'train.jsonl': mathdata.HASHES['train.jsonl'], 'test.jsonl': mathdata.HASHES['test.jsonl'],
    'night.jsonl': '7df506fe0cee4a49a3270a2f744090acf4328ff9c7c86e6a7f8b16d6a0c788be',
    'search.json': '481106236fe6865d867c6dc987a271c7d10f63d98b68e90bcb73b167a44ac903'}
# Three additional fixed assignments per template. Each of the eight names
# belongs to just one of the two focal roles throughout training.
EXTRA = """Aarav Abram Alonso Amias Anders Ansel
Arjun Armin Asher Callan Cassian Cormac
Dario Dorian Eamon Ewan Enzo Finnian
Adela Adelina Aileen Amira Arden Astrid
Galen Hadrian Idris Ilya Jovan Kendrick
Beatriz Bria Catalina Dahlia Davina Delia
Kieran Della Lennox Edie Magnus Elara
Isla Katia Lina Livia Maren Orla
Pia Zoya Amelie Anneliese Briony Colette
Naveen Nolan Odin Oren Orson Otis
Pascal Ronan Soren Stellan Ulric Zaiden
Alessio Amnon Arvid Arwin Bastian Burke
Davi Dion Eitan Ennis Florian Franklin
Coralie Francesca Gia Ilona Leonie Louisa
Henrik Joachim Kian Leandro Lorcan Mauro
Rafi Ruben Saul Teo Thiago Viktor""".splitlines()


def require(ok, why):
    if not ok:
        raise ValueError(str(why))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def packed(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def verify(data):
    for name, expected in INPUTS.items():
        require(digest(data/name) == expected, name)
    search = json.loads((data/'search.json').read_bytes())
    require(search['selected'] == RATES, 'Search changed')
    for arm, rate in RATES.items():
        grid = sorted(search['grid'][arm], key=lambda x:x['lr'])
        require(all(math.isfinite(x['train_loss_last10_mean']) for x in grid), 'Loss')
        best = min(grid, key=lambda x:(x['train_loss_last10_mean'], x['lr']))
        require(best['lr'] == rate and 0 < grid.index(best) < len(grid)-1, 'Rate at boundary')


def replace(text, old, new):
    mapping = dict(zip(old, new, strict=True))
    return WORD.sub(lambda m: mapping.get(m[0], m[0]), text)


def background():
    split = csv.DictReader(mathdata.verified(HERE/'gsm8k_split.csv').decode().splitlines())
    ids = [int(x['train_index_0based']) for x in split if x['split'] in set('ABCDE')]
    require(len(set(ids)) == len(ids) == 6400 and set(FAMILIES) <= set(ids), 'Split')
    return [f'train-{i}' for i in ids if i not in FAMILIES]


def build(data):
    verify(data)
    raw = list(map(json.loads, (data/'train.jsonl').read_bytes().splitlines()))
    test = list(map(json.loads, (data/'test.jsonl').read_bytes().splitlines()))
    previous = [r for r in map(json.loads, (data/'night.jsonl').read_bytes().splitlines())
                if r['source_id'] in FAMILIES]
    norm = lambda q: ' '.join(q.lower().split())
    originals = {norm(r['question']) for r in raw + test}
    bg = {int(t.split('-')[1]) for t in background()}
    words = set(WORD.findall(' '.join(raw[i]['question']+' '+raw[i]['answer'] for i in bg).lower()))
    training, panel, assigned = {}, [], set()
    for f, src in enumerate(FAMILIES):
        q = raw[src]['question']
        ref = [x for x in previous if x['source_id']==src]
        original, control = ref[0]['names'], ref[0]['new_names']
        extra = EXTRA[f].split()
        mappings = [original] + [extra[j:j+2] for j in (0, 2, 4)]
        names = {n.lower() for n in original + extra + control}
        require(len(names)==10 and names.isdisjoint(words | assigned), (src,'name leakage'))
        assigned.update(names)
        require(all(r['names']==original and r['new_names']==control for r in ref), src)
        forbid = {tuple(NUMBER.findall(r['original'])) for r in ref}
        pool = list(parents(src, q, forbid))
        require(len(pool)==48 and len({a.split('####')[-1] for _,a in pool})==48, src)
        for i,(question,answer) in enumerate(pool):
            require(tuple(NUMBER.findall(question)) not in forbid and question!=q, 'Overlap')
            require(all(set(original) <= set(WORD.findall(s)) for s in (question,answer)), src)
            if i < 32:
                for j,pair in enumerate(mappings):
                    key = f'family-{src}-{i}-{j}'
                    training[key] = dict(id=key, question=replace(question,original,pair),
                                         answer=replace(answer,original,pair))
                continue
            pair = mappings[i%4]
            panel.append(dict(id=f'heldout-{src}-{i}', source_id=src, panel='heldout',
                              names=pair, new_names=control, variant=i-32, target=None,
                              gold=answer.split('####')[-1].strip(),
                              original=replace(question,original,pair),
                              swapped=replace(question,original,pair[::-1]),
                              new_original=replace(question,original,control),
                              new_swapped=replace(question,original,control[::-1])))
        panel.extend(ref)
    trained = {norm(r['question']) for r in training.values()}
    require(len(trained)==len(training)==2048 and trained.isdisjoint(originals), 'Training overlap')
    questions = {norm(r[k]) for r in panel for k in SIDES}
    require(len(questions)==4*len(panel)==1792 and questions.isdisjoint(originals | trained),
            'Evaluation overlap')
    for r in panel:
        for k,names in zip(SIDES, (r['names'],r['names'][::-1],r['new_names'],r['new_names'][::-1])):
            require(replace(r['original'],r['names'],names)==r[k], r['id'])
    return training, panel


def tier(f, condition):
    return 341 if condition=='uniform' else TIERS[(f+CONDITIONS.index(condition))%4]


def assignments(count, family, seed):
    # Lower levels are prefixes of the same family pool, balanced across names.
    # In each group of four parents one starts at each assignment.
    if count in (4,16,64,1280):
        forms = {4:1,16:1,64:2,1280:4}[count]
        return [(i,(i+j)%4) for i in range(min(count,32)) for j in range(forms)] * (
            10 if count==1280 else 1)
    require(count==341, count)
    # 128 distinct forms, two or three exposures per form, name totals 85/86.
    seq = [(i,(i+j)%4) for j in range(4) for i in range(32)]
    start = 4 * ((family + seed) % 32)
    return seq*2 + (seq+seq)[start:start+85]


def parent_key(key):
    return key.rsplit('-',1)[0] if key.startswith('family-') else key


def schedule(seed, condition):
    require(seed in SEEDS and condition in CONDITIONS, 'Unknown design')
    rng = random.Random(f'frequency-v1-{seed}')
    negative = background()
    rng.shuffle(negative)
    bg = negative*4 + negative[:1008]
    # Assign one fixed stream of positions to each tier and slot. Across the
    # rotations only the family identity changes. Background stays byte-identical.
    events = []
    for i in range(16):
        events.extend([i]*(341 if condition=='uniform' else TIERS[i%4]))
    # First freeze which rows belong to the background across ALL conditions.
    mask = [False]*len(bg) + [True]*5456
    rng.shuffle(mask)
    rng.shuffle(events)
    positions = {k:[] for k in range(-1,16)}
    for pos,selected in enumerate(mask):
        positions[events.pop() if selected else -1].append(pos)
    streams = {-1:bg}
    for f,src in enumerate(FAMILIES):
        index = f if condition=='uniform' else f//4*4 + (f+CONDITIONS.index(condition))%4
        count = tier(f,condition)
        rows = [f'family-{src}-{i}-{j}' for i,j in assignments(count,f,seed)]
        streams[index] = rows
    order = [None]*32000
    for index,rows in streams.items():
        # Repair collisions within this stream only. Position counts per
        # update never change. Restart this stream if its tail is infeasible.
        rng = random.Random(f'{seed}-{index}-rows')
        for _ in range(50):
            pool = rows.copy()
            rng.shuffle(pool)
            used, last = set(), -1
            for pos in positions[index]:
                if pos//64 != last:
                    used, last = set(), pos//64
                idx = next((k for k in range(len(pool)-1,-1,-1) if parent_key(pool[k]) not in used), None)
                if idx is None:
                    break
                order[pos] = pool.pop(idx)
                used.add(parent_key(order[pos]))
            else:
                require(not pool, 'Unconsumed quota')
                break
        else:
            raise ValueError('Cannot separate repeated forms')
    require(None not in order and not events, 'Quota')
    return order


def audit(seed, condition):
    order = schedule(seed,condition)
    counts = Counter(order)
    bg = [i if i.startswith('train-') else None for i in order]
    require(set(bg)-{None} == set(background()) and bg.count(None)==5456, 'Budget')
    require(all(len(set(map(parent_key,order[i:i+64])))==64 for i in range(0,32000,64)),
            'Within-batch repeated numerical parent')
    exposure = {}
    for f,src in enumerate(FAMILIES):
        n = tier(f,condition)
        wanted = Counter(f'family-{src}-{i}-{j}' for i,j in assignments(n,f,seed))
        require(all(counts[k]==v for k,v in wanted.items()) and sum(wanted.values())==n,src)
        names = [sum(v for k,v in wanted.items() if k.endswith('-'+str(j))) for j in range(4)]
        require(max(names)-min(names)<=1, 'Unbalanced assignments')
        exposure[str(src)] = dict(events=n,parents=len({k.split('-')[2] for k in wanted}),
                                  forms=len(wanted),by_assignment=names)
    return dict(order_sha256=hashlib.sha256(json.dumps(order).encode()).hexdigest(),
                background_sha256=hashlib.sha256(packed(bg)).hexdigest(),exposure=exposure)


def source_hashes():
    scripts = ('frequency_design frequency_parents frequency_stats frequency_report '
               'frequency_train frequency_worker train evaluation mathdata matched_plan '
               'compute_budget worker report rebind_report night_report').split()
    files = [HERE/(x+'.py') for x in scripts]+[HERE/'gsm8k_split.csv']
    files += [HERE.parent/path for path in (
        'open_adamw_vt/train.py','open_adamw_vt/sources.py','open_adamw_vt/data.py',
        'open_adamw_vt/probes.py','e4f_code/vartrace/reuse/optim.py','analysis/vt_rescore.py',
        'e4f_code/vartrace/vt_generate.py','e4f_code/vartrace/vt_task.py')]
    return {f.relative_to(HERE.parent).as_posix():digest(f) for f in files}


def content_hash(training,panel):
    return hashlib.sha256(packed([training,panel])).hexdigest()


def protocol(data):
    bank,panel = build(data)
    schedules = {str(seed):{c:audit(seed,c) for c in CONDITIONS} for seed in SEEDS}
    for run in schedules.values():
        require(len({x['background_sha256'] for x in run.values()})==1,'Background changed')
    return dict(code=source_hashes(), data=INPUTS, content_sha256=content_hash(bank,panel),
                revision=REVISION, jobs=JOBS, schedules=schedules, rates=RATES, aux_lr=3e-5,
                selection='Frozen GSM8K calibration, minimum mean train loss steps 491-500',
                families=list(FAMILIES),tiers=list(TIERS),uniform=341,orders=list(SEEDS),
                steps=500,batch=64,microbatch=8,background=26544,intervention=5456,
                primary='Step 500 heldout accuracy interaction, high minus low and pooled minus uniform',
                secondary='Individual tiers, new names, legacy fresh, dual joint, official test, same training FLOPs',
                uncertainty='Crossed order and family bootstrap stratified by initial slot, pointwise 95%')
