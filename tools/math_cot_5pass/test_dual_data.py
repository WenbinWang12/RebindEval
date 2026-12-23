"""CPU checks against the frozen archive and the original five-way split."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
import tempfile
import unittest
from zipfile import ZipFile

if __package__:
    from . import dual_data as dd
else:
    import dual_data as dd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORT = ROOT / 'reports/math_cot_5pass_20261221'
LOCATIONS = (ROOT / 'data', ROOT.parent / 'data', REPORT / 'comparability_20261223',
             REPORT / 'frequency_20261223/data')
FILES = ('candidate_dual.zip', 'candidate_manifest.json', 'train.jsonl', 'test.jsonl')
INPUTS = {k: next((p / k for p in LOCATIONS if (p / k).is_file()), None) for k in FILES}


class ByteTokenizer:
    eos_token_id = 256

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError('Unexpected special tokens')
        return list(text.encode())


@unittest.skipUnless(all(INPUTS.values()), 'Requires the dual archive and the two GSM8K inputs')
class TestDualData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.data = Path(tmp.name)
        for k, source in INPUTS.items():
            shutil.copyfile(source, cls.data / k)
        cls.archive = ZipFile(cls.data / 'candidate_dual.zip')
        cls.addClassCleanup(cls.archive.close)
        cls.train = cls.read('train_bank.jsonl')
        cls.panel = cls.read('eval.jsonl')
        split = csv.DictReader((HERE / 'gsm8k_split.csv').read_text().splitlines())
        cls.main = [dict(id='train-' + x['train_index_0based'], ids=[1, 2], start=1, answer='2')
                    for x in split if x['split'] in set('ABCDE')]
        cls.original = {x['id']: x for x in cls.main}

    @classmethod
    def read(cls, key):
        return {v['id']: v for v in map(json.loads, cls.archive.read(key).splitlines())}

    def check_batches(self, ids):
        self.assertEqual(len(ids), 32000)
        for i in range(0, 32000, 64):
            parents = {(self.train[k]['source'], self.train[k]['parent']) if k in self.train else k
                       for k in ids[i:i+64]}
            self.assertEqual(len(parents), 64, i)

    def test_all_orders(self):
        for seed in (20261223, 20261224, 20261225):
            baseline = None
            by_source = Counter()
            for cond in ('r0', 'r1', 'r2', 'r3', 'uniform'):
                ids = dd.order_ids(self.data, seed, cond)
                self.assertEqual(ids, self.archive.read(f'orders/{seed}_{cond}.txt').decode().splitlines())
                self.check_batches(ids)
                bg = [(i, k) for i, k in enumerate(ids) if k in self.original]
                self.assertEqual(len(bg), 21088)
                if baseline is None:
                    baseline = bg
                self.assertEqual(bg, baseline)
                n = Counter(k for k in ids if k in self.train)
                self.assertEqual(sum(n.values()), 10912)
                self.assertTrue(all(n[k[:-1] + str(1-int(k[-1]))] == v for k, v in n.items()))
                tiers = Counter(self.train[k]['source'] for k in ids if k.endswith('-q0'))
                self.assertEqual(sorted(tiers.values()), [341]*16 if cond == 'uniform'
                                 else sorted([1280, 64, 16, 4]*4))
                by_source.update(tiers.items())
            self.assertEqual(len(by_source), 80)
            self.assertEqual(set(by_source.values()), {1})

    def test_prompt_trace_and_metadata(self):
        expected = self.archive.read('orders/20261224_r2.txt').decode().splitlines()
        tiers = Counter(self.train[k]['source'] for k in expected if k.endswith('-q0'))
        for fmt in ('natural', 'equations'):
            order, rows = dd.materialize(self.data, self.main*5, ByteTokenizer(), fmt, 20261224, 'r2')
            self.assertEqual([r['id'] for r in order], expected)
            for k, r in {x['id']: x for x in order}.items():
                if k in self.original:
                    self.assertIs(r, self.original[k])
                    continue
                item = self.train[k]
                prefix = ('Question: ' + item[fmt] + '\nAnswer:\n').encode()
                self.assertEqual(r, dict(id=k, ids=list(prefix + item['answer'].encode()) + [256],
                                         start=len(prefix), answer=item['gold']))
            self.assertEqual(len(rows), 2048)
            self.assertEqual({(r['pair_id'], r['side']) for r in rows},
                             {(k, s) for k in self.panel for s in dd.SIDES})
            for r in rows:
                record = self.panel[r['pair_id']]
                q = record[r['side']]
                prefix = ('Question: ' + q[fmt] + '\nAnswer:\n').encode()
                self.assertEqual(r, dict(pair_id=record['id'], side=r['side'], source=record['source'],
                                         parent=record['parent'], target=record['target'],
                                         tier=tiers[record['source']], ids=list(prefix), start=len(prefix),
                                         answer=q['gold'], foil=q['foil'], trace=q['answer']))

    def test_calibration(self):
        ref = self.archive.read('orders/20261223_r0.txt').decode().splitlines()
        state = random.getstate()
        for fmt in ('natural', 'equations'):
            order, rows = dd.materialize(self.data, self.main, ByteTokenizer(), fmt, 20261226,
                                         'r0', calibration=True)
            self.assertEqual(rows, [])
            ids = [x['id'] for x in order]
            self.assertEqual(Counter(ids), Counter(ref))
            self.assertNotEqual(ids, ref)
            self.check_batches(ids)
            self.assertEqual(hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                             'b3edc932bb71153a1b54f55d2f1a83cb64c31712e1a04c79bcb677dc367e3827')
        self.assertEqual(random.getstate(), state)

    def test_reject_changes(self):
        for seed, cond, cal in [(20261226, 'r0', False), (20261223, 'r0', True),
                                (20261226, 'r1', True), (20261223, 'r4', False)]:
            with self.assertRaises(ValueError):
                dd.order_ids(self.data, seed, cond, cal)
        with self.assertRaises(ValueError):
            dd.materialize(self.data, self.main, ByteTokenizer(), 'wrong', 20261223, 'r0')
        with tempfile.TemporaryDirectory() as altered:
            for name in ('candidate_dual.zip', 'candidate_manifest.json'):
                p = Path(altered) / name
                raw = (self.data / name).read_bytes()
                p.write_bytes(raw + b' ')
                with self.assertRaisesRegex(ValueError, 'Changed candidate'):
                    dd.order_ids(Path(altered), 20261223, 'r0')
                p.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, 'Name leakage'):
            a, b = [self.train[f'family-499-0-0-q{i}'] for i in (0, 1)]
            dd._check_pair([dict(a, natural=a['natural'] + ' Cyril'), b],
                           a['names'], {'salvadore', 'santo', 'cyril'})


if __name__ == '__main__':
    unittest.main()
