"""Load the frozen GSM8K dual-query archive into the five-pass trainer."""
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
from zipfile import ZipFile

if __package__:
    from . import frequency_design as fd, mathdata
else:
    import frequency_design as fd
    import mathdata

ARCHIVE_SHA256 = '41b213ef638d4a884a728b9c0cf2465a41226ef31da12939b64ae6bd2f2a6c6b'
# The manifest was generated on Windows. Accept either checkout line ending.
MANIFEST_SHA256 = '45a94cbad70880558acb7cdff09c33f853f9c2781f41fa2e476e6108cc63fb75'
FORMATS = ('natural', 'equations')
SEEDS, CONDITIONS, SIDES = fd.SEEDS, fd.CONDITIONS, fd.SIDES
CALIBRATION_SEED = 20261226
BATCH = 64


def _read(data, files):
    raw = (data / 'candidate_dual.zip').read_bytes()
    fd.require(hashlib.sha256(raw).hexdigest() == ARCHIVE_SHA256, 'Changed candidate_dual.zip')
    manifest = (data / 'candidate_manifest.json').read_bytes().replace(b'\r\n', b'\n')
    fd.require(hashlib.sha256(manifest).hexdigest() == MANIFEST_SHA256, 'Changed candidate manifest')
    hashes = json.loads(manifest)['files']
    with ZipFile(BytesIO(raw)) as archive:
        fd.require(sorted(archive.namelist()) == sorted(hashes), 'Unexpected archive contents')
        result = {key: archive.read(key) for key in files}
    for key, content in result.items():
        fd.require(hashlib.sha256(content).hexdigest() == hashes[key], key)
    return result


def _parent(key):
    return key.rsplit('-', 2)[0] if key.startswith('family-') else key


def _reshuffle(ids):
    """Reorder the complete r0 multiset, keeping both queries in separate updates."""
    rng = random.Random(f'dual-calibration-{CALIBRATION_SEED}')
    parents = {key: _parent(key) for key in ids}
    for _ in range(50):
        shuffled = ids.copy()
        rng.shuffle(shuffled)
        used = set()
        for i in range(len(shuffled)):
            if i % BATCH == 0:
                used.clear()
            j = i
            while j < len(shuffled) and parents[shuffled[j]] in used:
                j += 1
            if j == len(shuffled):
                break  # An infeasible tail. Restart from the same multiset.
            shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
            used.add(parents[shuffled[i]])
        else:
            return shuffled
    raise ValueError('Could not separate calibration parents')


def _audit(ids, seed, condition):
    fd.require(len(ids) == 32000, 'Dual training budget')
    bg = Counter(k for k in ids if k.startswith('train-'))
    fd.require(set(bg) == set(fd.background()) and Counter(bg.values()) == {3: 4448, 4: 1936},
               'Background quota')
    targets = Counter(k for k in ids if k.startswith('family-'))
    expected = Counter()
    for f, src in enumerate(fd.FAMILIES):
        pairs = fd.assignments(fd.tier(f, condition), f, seed)
        expected.update(f'family-{src}-{i}-{j}-q{t}' for i, j in pairs for t in (0, 1))
    fd.require(targets == expected and sum(targets.values()) == 10912, 'Dual query quotas')
    for i in range(0, len(ids), BATCH):
        fd.require(len(set(map(_parent, ids[i:i+BATCH]))) == BATCH, f'Repeated parent at {i}')
    # Each q0 is paired with exactly one q1 by the per-ID quota check above.
    return Counter(int(k.split('-')[1]) for k in ids if k.endswith('-q0'))


def _load(data, seed, condition, calibration, examples):
    if calibration:
        fd.require(seed == CALIBRATION_SEED and condition == 'r0', 'Unexpected calibration')
        seed = SEEDS[0]
    fd.require(seed in SEEDS and condition in CONDITIONS, 'Unknown dual schedule')
    path = f'orders/{seed}_{condition}.txt'
    files = [path]
    if examples:
        files.extend(['families.jsonl', 'train_bank.jsonl'])
        if not calibration:
            files.append('eval.jsonl')
    raw = _read(data, files)
    ids = raw.pop(path).decode().splitlines()
    if calibration:
        ids = _reshuffle(ids)
    tiers = _audit(ids, seed, condition)
    return ids, tiers, {k: list(map(json.loads, v.splitlines())) for k, v in raw.items()}


def order_ids(data: Path, seed: int, condition: str, calibration: bool = False):
    return _load(data, seed, condition, calibration, examples=False)[0]


def _check_pair(pair, names, vocabulary):
    a, b = pair
    fd.require(a['gold'] == b['foil'] and b['gold'] == a['foil'] and a['gold'] != b['gold'],
               'Inconsistent query pair')
    for item, name in zip(pair, names, strict=True):
        fd.require(item['query'] == name and item['answer'].endswith('\n#### ' + item['gold']),
                   'Query or answer mismatch')
        for key in (*FORMATS, 'answer'):
            words = set(fd.WORD.findall(item[key].lower()))
            fd.require(words & vocabulary == {n.lower() for n in names}, 'Name leakage')
    for fmt in FORMATS:
        fd.require(a[fmt] != b[fmt] and a[fmt].rsplit(names[0], 1) == b[fmt].rsplit(names[1], 1),
                   'Queries changed beyond the requested name')


def _validate(data, files, bg):
    families = files['families.jsonl']
    fd.require(tuple(f['source'] for f in families) == fd.FAMILIES, 'Dual families')
    vocabulary = {n.lower() for f in families for p in [*f['names'], f['new_names']] for n in p}
    fd.require(len(vocabulary) == 160, 'Training and control names must be exclusive')
    raw = mathdata.verified(data / 'train.jsonl').splitlines()
    mathdata.verified(data / 'test.jsonl')
    for key in bg:
        r = json.loads(raw[int(key.split('-')[1])])
        words = fd.WORD.findall((r['question'] + ' ' + r['answer']).lower())
        fd.require(vocabulary.isdisjoint(words), f'Background name leakage in {key}')

    train = {r['id']: r for r in files['train_bank.jsonl']}
    panel = {r['id']: r for r in files.get('eval.jsonl', [])}
    fd.require(len(train) == len(files['train_bank.jsonl']) == 4096, 'Training bank size')
    if 'eval.jsonl' in files:
        fd.require(len(panel) == len(files['eval.jsonl']) == 512, 'Evaluation panel size')
    for f in families:
        src, pairs, new = f['source'], f['names'], f['new_names']
        facts = set()
        for i in range(48 if panel else 32):
            if i < 32:
                variants = [[train[f'family-{src}-{i}-{j}-q{t}'] for t in (0, 1)] for j in range(4)]
                mappings = pairs
                for variant, names in zip(variants, pairs, strict=True):
                    fd.require(all(r['names'] == names for r in variant), 'Training role assignment')
                records = [r for v in variants for r in v]
            else:
                records = [panel[f'heldout-{src}-{i}-q{t}'] for t in (0, 1)]
                names = pairs[i % 4]
                fd.require(all(r['names'] == names and r['new_names'] == new for r in records),
                           'Evaluation names')
                variants = [[r[side] for r in records] for side in SIDES]
                mappings = [names, names[::-1], new, new[::-1]]
            for r in records:
                fd.require((r['source'], r['parent'], r['target']) == (src, i, int(r['id'][-1])),
                           'Parent metadata')
            # Compare facts after removing the name assignment, including at the split boundary.
            system = fd.replace(variants[0][0]['equations'], mappings[0], pairs[0])
            fd.require(system not in facts, f'Reused facts for source {src}')
            facts.add(system)
            for variant, names in zip(variants, mappings, strict=True):
                _check_pair(variant, names, vocabulary)
                for ref, item in zip(variants[0], variant, strict=True):
                    fd.require(all(fd.replace(ref[k], mappings[0], names) == item[k]
                                   for k in (*FORMATS, 'answer')), 'Inconsistent renaming')
    return train, panel


def materialize(data: Path, main, tok, fmt: str, seed: int, condition: str, calibration: bool = False):
    """Encode the scheduled examples and prompt-only held-out queries for one run."""
    fd.require(fmt in FORMATS, 'Unknown dual format')
    ids, tiers, files = _load(data, seed, condition, calibration, examples=True)
    bank = {r['id']: r for r in main[:6400]}
    bg = {key for key in ids if key.startswith('train-')}
    fd.require(set(bank) == bg | {f'train-{src}' for src in fd.FAMILIES}, 'Original split')
    train, panel = _validate(data, files, bg)

    def encode(item):
        prompt, trace = mathdata.fields(dict(question=item[fmt], answer=item['answer']))
        return tok.encode(prompt, add_special_tokens=False), trace

    for key in dict.fromkeys(ids):
        if key in train:
            item = train[key]
            prefix, trace = encode(item)
            tokens = prefix + tok.encode(trace, add_special_tokens=False) + [tok.eos_token_id]
            bank[key] = dict(id=key, ids=tokens, start=len(prefix), answer=item['gold'])
    rows = []
    for key, r in panel.items():
        for side in SIDES:
            item = r[side]
            prefix, trace = encode(item)
            rows.append(dict(pair_id=key, side=side, source=r['source'], parent=r['parent'],
                             target=r['target'], tier=tiers[r['source']], ids=prefix,
                             start=len(prefix), answer=item['gold'], foil=item['foil'], trace=trace))
    random.Random(SEEDS[0]).shuffle(rows)
    return [bank[k] for k in ids], rows
