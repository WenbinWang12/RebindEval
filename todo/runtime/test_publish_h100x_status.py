"""Synthetic status and local-only Git tests; never publish or mutate experiments."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('publisher', Path(__file__).with_name('publish_h100x_status.py'))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class StatusTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root, self.igsm, self.vt = [self.base / name for name in ('project', 'igsm', 'vartrace')]
        self.launch = self.base / 'launch.json'
        write(self.launch, {'hostname': 'SECRET-HOST', 'processes': {}})

    def tearDown(self):
        self.temp.cleanup()

    def snapshot(self):
        return p.snapshot(self.root, self.igsm, self.vt, self.launch, process_check=lambda *a, **kw: True)

    def evidence(self, task, accepted=False):
        out = self.igsm if task == 'igsm' else self.vt
        count = p.EXPECTED[task]
        data = {'status': 'PASS' if accepted else 'PENDING', 'acceptance_complete': accepted,
                'registered': count, 'complete': count if accepted else 0,
                'final_complete': count if accepted else 0, 'evaluations': count * 10 if accepted else 0,
                'spectra': count if accepted else 0, 'blocks': {}, 'checked_utc': '2026-11-28T00:00:00+00:00'}
        if accepted:
            data['package'] = {'sha256': 'a' * 64, 'bytes': 20, 'units_not_reproduced': 0, 'scoring_conflicts': 0}
            data['spectra_package'] = {'sha256': 'b' * 64, 'bytes': 30}
            for key, name, pkgkey in (('offhost', 'OFFHOST_RECEIPT.json', 'package'),
                                      ('spectra_offhost', 'SPECTRA_OFFHOST_RECEIPT.json', 'spectra_package')):
                receipt = {'private': True, 'readback_verified': True, 'sha256': data[pkgkey]['sha256'],
                           'revision': 'c' * 40, 'repo': 'private-secret/repo'}
                write(out / name, receipt)
                data[key] = receipt
            if task == 'vartrace':
                data['valid_derivation_rescore'] = {'scoring_conflicts': 0}
        write(out / ('ACCEPTANCE.json' if accepted else 'PROGRESS.json'), data)
        return data

    def test_unstarted_and_partial_are_not_acceptance(self):
        value = self.snapshot()
        self.assertFalse(value['terminal'])
        self.assertEqual(value['tasks']['igsm']['status'], 'NOT_STARTED')
        self.assertEqual(value['tasks']['vartrace']['status'], 'WAITING_FOR_TASK01_ACCEPTANCE')
        self.assertIsNone(value['tasks']['igsm']['package_checks']['units_not_reproduced'])
        self.evidence('igsm')
        value = self.snapshot()
        self.assertEqual(value['tasks']['igsm']['counts']['registered'], 72)
        self.assertFalse(value['tasks']['igsm']['acceptance_complete'])
        self.assertNotIn('SECRET-HOST', json.dumps(value))

    def test_only_both_full_acceptance_receipts_end_successfully(self):
        self.evidence('igsm', True)
        value = self.snapshot()
        self.assertFalse(value['terminal'])
        self.assertTrue(value['tasks']['igsm']['acceptance_complete'])
        self.evidence('vartrace', True)
        value = self.snapshot()
        self.assertEqual(value['status'], 'ACCEPTED')
        self.assertTrue(value['terminal'])
        self.assertNotIn('private-secret', json.dumps(value))
        self.assertNotIn('completed', value['task03']['status'].lower())
        (self.vt / 'SPECTRA_OFFHOST_RECEIPT.json').unlink()
        self.assertFalse(self.snapshot()['tasks']['vartrace']['acceptance_complete'])

    def test_failure_is_terminal_with_only_sanitized_details(self):
        self.evidence('igsm')
        write(self.igsm / 'FAILURE_REPORT.json', {'failures': [{
            'cell': 'e4f-igsm-1p2b-M-q-k0-o22', 'attempt': 2, 'stage': 'evaluate', 'returncode': 7,
            'error': 'token-secret /private/path', 'last_50_log_lines': ['sensitive log']}],
            'problems': ['secret user host path']})
        value = self.snapshot()
        self.assertTrue(value['terminal'])
        self.assertEqual(value['status'], 'FAILED')
        self.assertEqual(value['tasks']['igsm']['failures'], [{
            'cell': 'e4f-igsm-1p2b-M-q-k0-o22', 'attempt': 2, 'stage': 'evaluate', 'returncode': 7}])
        for secret in ('token-secret', '/private/path', 'sensitive log', 'secret user'):
            self.assertNotIn(secret, json.dumps(value))

    def test_active_steps_and_completed_only_stage_costs(self):
        self.evidence('igsm')
        report = self.root / 'reports' / p.E4F / 'igsm/1.2b/components/k0-o22'
        run = self.base / 'run'
        cid = 'e4f-igsm-1p2b-M-q-k0-o22'
        write(report / 'CAMPAIGN.json', {'cells': [{'id': cid, 'run_dir': str(run)}]})
        write(report / 'workers' / cid / 'STATUS.json', {'status': 'running', 'attempt': 1,
              'active_stage': 'train', 'stages': [{'stage': 'train', 'returncode': 0, 'seconds': 999}]})
        run.mkdir()
        (run / 'metrics.jsonl').write_text('{"step":10}\n{"step":11}\n{"ste')
        value = self.snapshot()['tasks']['igsm']
        self.assertEqual(value['active_training_steps'], {'observed_cells': 1, 'min': 11, 'max': 11})
        self.assertIsNone(value['completed_cell_stage_seconds']['train']['median'])
        write(report / 'workers' / cid / 'STATUS.json', {'status': 'complete', 'attempt': 2, 'stages': [
            {'stage': 'train', 'returncode': 0, 'seconds': 100},
            {'stage': 'evaluate', 'returncode': 0, 'seconds': 200}]})
        value = self.snapshot()['tasks']['igsm']
        self.assertEqual(value['completed_cell_stage_seconds']['train'], {'observed_cells': 1, 'median': 100})
        self.assertEqual(value['completed_cell_stage_seconds']['evaluate']['median'], 200)
        self.assertEqual(value['attempt_counts'], {'2': 1})

    def test_timestamps_alone_do_not_trigger_a_commit(self):
        a = self.snapshot()
        b = json.loads(json.dumps(a))
        b['observed_utc'] = 'later'
        b['tasks']['igsm']['progress_checked_utc'] = 'later'
        self.assertEqual(p.comparable(a), p.comparable(b))


class LocalGitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.remote = self.base / 'remote.git'
        self.author = self.base / 'author'
        self.checkout = self.base / 'publisher'
        self.env = os.environ.copy()
        self.env.update(GIT_AUTHOR_NAME='test', GIT_AUTHOR_EMAIL='test@example.invalid',
                        GIT_COMMITTER_NAME='test', GIT_COMMITTER_EMAIL='test@example.invalid')
        self.git('init', '--bare', str(self.remote), cwd=self.base)
        self.git('init', '-b', 'main', str(self.author), cwd=self.base)
        (self.author / 'README.md').write_text('synthetic repo\n')
        self.git('add', '.', cwd=self.author)
        self.git('commit', '-m', 'initial', cwd=self.author)
        self.git('remote', 'add', 'origin', str(self.remote), cwd=self.author)
        self.git('push', '-u', 'origin', 'main', cwd=self.author)
        self.publisher = p.Publisher(self.checkout, str(self.remote), allow_local_remote=True)

    def tearDown(self):
        self.temp.cleanup()

    def git(self, *args, cwd):
        return subprocess.run(['git', *args], cwd=cwd, env=self.env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout.strip()

    def value(self, complete=0):
        return {'observed_utc': '2026-11-28T00:00:00Z', 'tasks': {'igsm': {'complete': complete}}}

    def test_publishes_only_status_and_deduplicates_aggregate(self):
        result = self.publisher.publish(self.value())
        self.assertTrue(result['published'])
        self.assertEqual(self.git('show', '--format=', '--name-only', result['commit'], cwd=self.checkout), p.TARGET)
        value = self.value()
        value['observed_utc'] = 'later'
        self.assertFalse(self.publisher.publish(value)['published'])
        self.assertFalse((self.author / p.TARGET).exists())  # Other checkout untouched.

    def test_rebases_only_owned_commit_after_another_writer(self):
        self.publisher.publish(self.value())
        # Create the same narrowly owned commit as a publish interrupted before push.
        target = self.checkout / p.TARGET
        target.write_text(json.dumps(self.value(1)))
        self.publisher.git('add', '--', p.TARGET)
        self.publisher.git('commit', '-m', p.COMMIT_SUBJECT, '--', p.TARGET)
        self.git('pull', '--ff-only', cwd=self.author)
        (self.author / 'source-update.md').write_text('independent author update\n')
        self.git('add', 'source-update.md', cwd=self.author)
        self.git('commit', '-m', 'source update', cwd=self.author)
        self.git('push', cwd=self.author)
        result = self.publisher.publish(self.value(1))
        self.assertTrue(result['published'])
        self.assertEqual((self.checkout / 'source-update.md').read_text(), 'independent author update\n')
        self.assertEqual(p.read(target)['tasks']['igsm']['complete'], 1)

    def test_refuses_unowned_checkout_or_unrelated_local_commit(self):
        self.publisher.prepare()
        marker = self.checkout / '.git/H100X_PUBLISHER_OWNER.json'
        raw = marker.read_bytes()
        marker.unlink()
        with self.assertRaisesRegex(p.GitPublicationError, 'not owned'):
            self.publisher.publish(self.value())
        marker.write_bytes(raw)
        (self.checkout / 'unrelated.md').write_text('do not rewrite me\n')
        self.publisher.git('add', 'unrelated.md')
        self.publisher.git('commit', '-m', 'unrelated')
        with self.assertRaisesRegex(p.GitPublicationError, 'not created'):
            self.publisher.publish(self.value())
        self.assertEqual((self.checkout / 'unrelated.md').read_text(), 'do not rewrite me\n')


if __name__ == '__main__':
    unittest.main()
