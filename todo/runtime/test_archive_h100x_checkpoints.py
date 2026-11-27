"""Synthetic checkpoint persistence/restore tests. No network, GPUs or real weights."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import logging
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.parse import unquote, urlparse

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location('archive_test', HERE / 'archive_h100x_checkpoints.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
spec = importlib.util.spec_from_file_location('restore_test', HERE / 'restore_h100x_checkpoints.py')
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=3) + '\n')


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


class FakeApi:
    endpoint = 'https://hf-mirror.com'

    def __init__(self):
        self.private, self.lfs = True, True
        self.current, self.revisions, self.uploads = {}, {}, []
        self.sha = '0' * 40
        self.revisions[self.sha] = {}
        self.lock = threading.RLock()

    def repo_info(self, *args, **kwargs):
        return SimpleNamespace(private=self.private, sha=self.sha)

    def upload_file(self, path_or_fileobj, path_in_repo, **kwargs):
        payload = Path(path_or_fileobj).read_bytes()
        with self.lock:
            self.current[path_in_repo] = payload
            self.uploads.append(path_in_repo)
            self.sha = f'{len(self.uploads):040x}'
            self.revisions[self.sha] = dict(self.current)
            return SimpleNamespace(oid=self.sha)

    def get_paths_info(self, repo, paths, revision=None, **kwargs):
        values = self.revisions[revision]
        return [SimpleNamespace(size=len(values[p]), lfs={'size': len(values[p]), 'sha256': digest(values[p])} if self.lfs else None)
                for p in paths if p in values]

    def download(self, url, target, size, sha, token):
        path = unquote(urlparse(url).path).split('/resolve/', 1)[1]
        rev, name = path.split('/', 1)
        payload = self.revisions[rev][name]
        if len(payload) != size or digest(payload) != sha:
            raise ValueError('Synthetic readback differs')
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        return target


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir='/gemini/user/private')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.work = self.root / 'archive'
        self.api = FakeApi()
        self.cp, self.campaign = self.make_campaign()
        self.cell = self.campaign['cells'][0]
        self.output = io.StringIO()
        self.addCleanup(patch.stopall)
        patch.object(a.PIPELINE, 'download_readback', self.api.download).start()

    def make_campaign(self, count=1, stage='components', block='k2-o22', task='vartrace'):
        cells = []
        for index in range(count):
            cid = f'{task}-{block}-cell{index}'
            run = self.root / 'runs' / cid
            run.mkdir(parents=True, exist_ok=True)
            payload = b'synthetic full checkpoint' + str(index).encode()
            for name in ('checkpoint-0682.pt', 'checkpoint-final.pt', 'checkpoint-best.pt'):
                (run / name).write_bytes(payload)
            manifest = {'status': 'pass', 'steps': 682,
                        'checkpoint_reports': [{'path': str(run / 'checkpoint-0682.pt'), 'sha256': digest(payload)}],
                        'best_checkpoint': {'path': str(run / 'checkpoint-best.pt'), 'source_path': str(run / 'checkpoint-0682.pt'), 'sha256': digest(payload)},
                        'recipe_hash': 'a' * 64, 'data_hash': 'b' * 64, 'source_manifest': {'code': 'c' * 64}}
            write(run / 'run_manifest.json', manifest)
            write(run / 'recipe.json', {'synthetic': True})
            cells.append({'id': cid, 'run_dir': str(run), 'steps': 682})
        campaign = {'hosts': {'h100x': {}}, 'size': '1.2b', 'cells': cells,
                    'e4f': {'task': task, 'size': '1.2b', 'stage': stage, 'block': block}}
        cp = self.root / 'reports/RR_E4F_20261121' / task / '1.2b' / stage / block / 'CAMPAIGN.json'
        write(cp, campaign)
        return cp, campaign

    def archive(self, cp=None, campaign=None, cell=None, **kwargs):
        with contextlib.redirect_stdout(self.output):
            return a.archive_cell(self.api, 'private/repo', cp or self.cp, campaign or self.campaign,
                                  cell or self.cell, self.work, 'synthetic-token', part_bytes=7, **kwargs)

    def cell_dir(self):
        return self.work / 'cells' / a.sha(self.cp) / self.cell['id']

    def test_aliases_deduplicate_and_originals_preserved(self):
        receipt = self.archive()
        manifest = a.read(self.cell_dir() / 'MANIFEST.json')
        self.assertEqual(receipt['checkpoint_aliases'], 3)
        self.assertEqual(receipt['unique_checkpoint_objects'], 1)
        self.assertEqual(receipt['endpoint'], a.ENDPOINT)
        self.assertEqual(len(manifest['objects'][0]['parts']), 4)
        self.assertEqual(a.decode_provenance(manifest['provenance']['CAMPAIGN.json']), self.cp.read_bytes())
        self.assertEqual(a.verify_cell_receipt(self.cp, self.campaign, self.cell, self.cell_dir()), receipt)
        self.assertEqual(len(list(Path(self.cell['run_dir']).glob('checkpoint-*.pt'))), 3)

    def test_all_distinct_saved_states_preserved(self):
        run = Path(self.cell['run_dir'])
        earlier = b'earlier checkpoint bytes'
        (run / 'checkpoint-0068.pt').write_bytes(earlier)
        (run / 'checkpoint-best.pt').write_bytes(earlier)
        manifest = a.read(run / 'run_manifest.json')
        manifest['checkpoint_reports'].append({'path': str(run / 'checkpoint-0068.pt'), 'sha256': digest(earlier)})
        manifest['best_checkpoint'].update(source_path=str(run / 'checkpoint-0068.pt'), sha256=digest(earlier))
        write(run / 'run_manifest.json', manifest)
        receipt = self.archive()
        self.assertEqual(receipt['checkpoint_aliases'], 4)
        self.assertEqual(receipt['unique_checkpoint_objects'], 2)
        a.verify_cell_receipt(self.cp, self.campaign, self.cell, self.cell_dir())

    def test_missing_extra_and_changed_aliases_fail(self):
        run = Path(self.cell['run_dir'])
        (run / 'checkpoint-extra.pt').write_bytes(b'x')
        with self.assertRaises(ValueError):
            self.archive()
        (run / 'checkpoint-extra.pt').unlink()
        (run / 'checkpoint-best.pt').write_bytes(b'bad')
        with self.assertRaises(ValueError):
            self.archive()
        (run / 'checkpoint-best.pt').unlink()
        with self.assertRaises(ValueError):
            self.archive()
        self.assertEqual(self.api.uploads, [])

    def test_public_repo_or_wrong_endpoint_refused(self):
        self.api.private = False
        with self.assertRaises(ValueError):
            self.archive()
        self.api.private = True
        self.api.endpoint = 'https://huggingface.co'
        with self.assertRaises(ValueError):
            self.archive()

    def test_part_lfs_digest_mismatch_refused(self):
        self.api.get_paths_info = Mock(return_value=[SimpleNamespace(size=3, lfs={'size': 3, 'sha256': 'f' * 64})])
        with self.assertRaisesRegex(ValueError, 'LFS'):
            a.remote_part_evidence(self.api, 'private/repo', 'part', 'a' * 40, 3, digest(b'abc'), self.work, 'x')

    def test_missing_lfs_uses_pinned_independent_download(self):
        self.api.lfs = False
        receipt = self.archive()
        manifest = a.read(self.cell_dir() / 'MANIFEST.json')
        self.assertTrue(all(x['verification'] == 'pinned_download_sha256_and_size' for x in manifest['objects'][0]['parts']))
        self.assertTrue(receipt['parts_remote_verified'])

    def test_legacy_fallback_readback_files_do_not_block_parallel_resume(self):
        self.api.lfs = False
        payload = (Path(self.cell['run_dir']) / 'checkpoint-0682.pt').read_bytes()[:7]
        legacy = self.work / 'part-readback' / digest(payload)
        legacy.parent.mkdir(parents=True)
        legacy.write_bytes(payload)
        self.archive()
        self.assertEqual(legacy.read_bytes(), payload)

    def test_mutable_revision_refused(self):
        with self.assertRaisesRegex(ValueError, 'immutable'):
            a.remote_part_evidence(self.api, 'private/repo', 'part', 'main', 3, digest(b'abc'), self.work, 'x')

    def test_manifest_readback_failure_never_creates_complete(self):
        with patch.object(a.PIPELINE, 'download_readback', side_effect=RuntimeError('Synthetic failure')):
            with self.assertRaises(RuntimeError):
                self.archive()
        self.assertFalse((self.cell_dir() / 'COMPLETE.json').exists())
        parts_before = len([p for p in self.api.uploads if '/objects/' in p])
        self.archive()
        self.assertEqual(len([p for p in self.api.uploads if '/objects/' in p]), parts_before)

    def test_remote_recovery_receipt_must_verify_before_local_completion(self):
        def failed_receipt(url, target, size, sha, token):
            if urlparse(url).path.endswith('/COMPLETE.json'):
                raise RuntimeError('Synthetic recovery receipt readback failure')
            return self.api.download(url, target, size, sha, token)
        with patch.object(a.PIPELINE, 'download_readback', failed_receipt):
            with self.assertRaisesRegex(RuntimeError, 'recovery receipt readback'):
                self.archive()
        self.assertFalse((self.cell_dir() / 'COMPLETE.json').exists())
        self.assertFalse((self.cell_dir() / 'RECEIPT_OFFHOST.json').exists())
        parts_before = len([p for p in self.api.uploads if '/objects/' in p])
        self.archive()
        self.assertEqual(len([p for p in self.api.uploads if '/objects/' in p]), parts_before)
        proof = a.read(self.cell_dir() / 'RECEIPT_OFFHOST.json')
        self.assertEqual(self.api.revisions[proof['revision']][proof['path']],
                         (self.cell_dir() / 'COMPLETE.json').read_bytes())

    def test_recovery_receipt_proof_missing_or_corrupt_prevents_acceptance(self):
        self.archive()
        proof_path = self.cell_dir() / 'RECEIPT_OFFHOST.json'
        proof = a.read(proof_path)
        proof['revision'] = 'main'
        write(proof_path, proof)
        with self.assertRaisesRegex(ValueError, 'off-host verification'):
            a.verify_cell_receipt(self.cp, self.campaign, self.cell, self.cell_dir())
        proof_path.unlink()
        with self.assertRaisesRegex(ValueError, 'off-host verification'):
            a.verify_cell_receipt(self.cp, self.campaign, self.cell, self.cell_dir())

    def test_success_resume_checks_local_receipt_without_reupload(self):
        self.archive()
        before = len(self.api.uploads)
        self.archive()
        self.assertEqual(len(self.api.uploads), before)
        path = self.cell_dir() / 'COMPLETE.json'
        receipt = a.read(path)
        receipt['unique_checkpoint_bytes'] += 1
        write(path, receipt)
        with self.assertRaisesRegex(ValueError, 'totals'):
            self.archive()

    def test_current_trainer_provenance_is_bound(self):
        self.archive()
        run = Path(self.cell['run_dir'])
        manifest = a.read(run / 'run_manifest.json')
        manifest['data_hash'] = 'f' * 64
        write(run / 'run_manifest.json', manifest)
        with self.assertRaises(ValueError):
            a.verify_cell_receipt(self.cp, self.campaign, self.cell, self.cell_dir())

    def test_bounded_transient_retries_and_sensitive_error_suppression(self):
        import requests
        call = Mock(side_effect=[requests.ConnectionError('SECRET URL'), requests.ConnectionError('SECRET URL'), 7])
        pause = Mock()
        self.assertEqual(a.bounded_remote(call, sleep_fn=pause), 7)
        self.assertEqual(call.call_count, 3)
        call = Mock(side_effect=requests.ConnectionError('SECRET URL'))
        with self.assertRaisesRegex(RuntimeError, 'transport retries exhausted') as caught:
            a.bounded_remote(call, sleep_fn=pause)
        self.assertNotIn('SECRET', str(caught.exception))
        self.assertEqual(call.call_count, 3)

    def test_nonretryable_auth_error_only_called_once(self):
        import requests
        error = requests.HTTPError('SECRET URL', response=SimpleNamespace(status_code=403))
        call = Mock(side_effect=error)
        with self.assertRaisesRegex(RuntimeError, 'HTTP 403'):
            a.bounded_remote(call, sleep_fn=Mock())
        self.assertEqual(call.call_count, 1)

    def test_hf_transport_default_timeout_preserves_requests_and_explicit_limits(self):
        import requests
        from huggingface_hub import configure_http_backend
        from huggingface_hub.utils import get_session
        self.addCleanup(configure_http_backend)
        a.configure_hf_transport()
        session = get_session()
        request = requests.Request('PUT', 'https://mirror.invalid/upload?signature=synthetic',
                                   headers={'Authorization': 'Bearer synthetic-token'}, data=b'checkpoint').prepare()
        with patch.object(requests.Session, 'send', return_value=object()) as send:
            for supplied, expected in [({}, (20, 120)), ({'timeout': None}, (20, 120)),
                    ({'timeout': 9}, 9), ({'timeout': (3, 15)}, (3, 15)),
                    ({'timeout': (None, 30)}, (20, 30)), ({'timeout': (5, None)}, (5, 120))]:
                session.send(request, **supplied)
                self.assertIs(send.call_args.args[0], request)
                self.assertEqual(send.call_args.kwargs['timeout'], expected)
                self.assertEqual(request.headers['Authorization'], 'Bearer synthetic-token')
                self.assertEqual(request.body, b'checkpoint')
        sessions = []
        thread = threading.Thread(target=lambda: sessions.append(get_session()))
        thread.start()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertIsNot(sessions[0], session)
        self.assertIs(type(sessions[0]), type(session))

    def test_hf_timeout_retry_logs_and_terminal_stage_error_are_sanitized(self):
        import requests
        from huggingface_hub import configure_http_backend
        from huggingface_hub.utils._http import http_backoff
        self.addCleanup(configure_http_backend)
        a.configure_hf_transport()
        logger = logging.getLogger('huggingface_hub.utils._http')
        with patch.object(requests.Session, 'send', side_effect=requests.ReadTimeout('SECRET signed URL token')), \
                patch('huggingface_hub.utils._http.time.sleep'), \
                self.assertLogs(logger, level='WARNING') as logged:
            with self.assertRaisesRegex(RuntimeError, 'Checkpoint part upload transport retries exhausted') as caught:
                a.bounded_remote(lambda: http_backoff('PUT', 'https://mirror.invalid/SECRET?token=SECRET',
                    max_retries=1), attempts=2, sleep_fn=Mock(), stage='part upload')
        self.assertNotIn('SECRET', str(caught.exception))
        self.assertNotIn('SECRET', '\n'.join(logged.output))
        self.assertTrue(any('details withheld' in line for line in logged.output))

    def test_discovery_formal_only_and_future_spectral(self):
        smoke = self.cp.parents[2] / 'smoke_h100x/CAMPAIGN.json'
        write(smoke, self.campaign)
        self.make_campaign(stage='spectral_prescreen')
        self.assertEqual(len(list(a.completed_candidates(self.root))), 2)

    def test_progress_is_reported_after_each_verified_part(self):
        events = []
        self.archive(progress=events.append)
        self.assertEqual(len(events), 4)
        self.assertEqual(events[-1]['verified_bytes'], events[-1]['total_bytes'])

    def test_parallel_completion_keeps_manifest_order_and_contiguous_progress(self):
        original = self.api.upload_file
        release_first = threading.Event()
        events = []
        active = maximum = 0
        guard = threading.Lock()
        def upload(path_or_fileobj, path_in_repo, **kwargs):
            nonlocal active, maximum
            if '/objects/' not in path_in_repo:
                return original(path_or_fileobj, path_in_repo, **kwargs)
            with guard:
                active += 1
                maximum = max(maximum, active)
            try:
                if path_in_repo.endswith('/part0000'):
                    if not release_first.wait(5):
                        raise AssertionError('Second part never completed before first')
                return original(path_or_fileobj, path_in_repo, **kwargs)
            finally:
                with guard:
                    active -= 1
        def progress(detail):
            events.append(detail)
            if detail['remote_verified_bytes'] > detail['verified_bytes']:
                release_first.set()
        self.api.upload_file = upload
        receipt = self.archive(progress=progress)
        manifest = a.read(self.cell_dir() / 'MANIFEST.json')
        parts = manifest['objects'][0]['parts']
        self.assertEqual(maximum, 2)
        self.assertEqual(receipt['upload_workers'], 2)
        self.assertEqual([part['offset'] for part in parts], [0, 7, 14, 21])
        self.assertEqual(events[0]['verified_bytes'], 0)
        self.assertGreater(events[0]['remote_verified_bytes'], 0)
        self.assertEqual([e['verified_bytes'] for e in events], sorted(e['verified_bytes'] for e in events))
        self.assertEqual(events[-1]['verified_bytes'], manifest['objects'][0]['bytes'])
        self.assertTrue(all((self.work / 'objects' / manifest['objects'][0]['sha256'] / f'part{i:04d}').exists() for i in range(4)))

    def test_pending_parts_are_bounded_by_configured_workers(self):
        # More source parts than workers: an unbounded producer would stage a
        # fifth part while all four upload threads are deliberately blocked.
        run = Path(self.cell['run_dir'])
        payload = b'synthetic bounded queue full checkpoint' * 3
        for path in run.glob('checkpoint-*.pt'):
            path.write_bytes(payload)
        trainer = a.read(run / 'run_manifest.json')
        trainer['checkpoint_reports'][0]['sha256'] = digest(payload)
        trainer['best_checkpoint']['sha256'] = digest(payload)
        write(run / 'run_manifest.json', trainer)
        original, reached, release = a.upload_part, threading.Event(), threading.Event()
        guard = threading.Lock()
        active = maximum = 0
        errors = []
        def blocked(*args, **kwargs):
            nonlocal active, maximum
            with guard:
                active += 1
                maximum = max(maximum, active)
                if active == 4:
                    reached.set()
            try:
                if not release.wait(5):
                    raise AssertionError('Test part release timed out')
                return original(*args, **kwargs)
            finally:
                with guard:
                    active -= 1
        def run():
            try:
                self.archive(upload_workers=4)
            except Exception as exc:
                errors.append(exc)
        with patch.object(a, 'upload_part', blocked):
            thread = threading.Thread(target=run)
            thread.start()
            try:
                self.assertTrue(reached.wait(5))
                staged = [p for p in (self.work / 'objects').glob('*/part*') if p.suffix != '.json']
                self.assertEqual(len(staged), 4)
                self.assertLessEqual(sum(p.stat().st_size for p in staged), 4 * 7)
            finally:
                release.set()
                thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(maximum, 4)

    def test_failed_parallel_part_drains_running_work_and_resumes_saved_proofs(self):
        original = a.upload_part
        started, release, failure_seen = threading.Event(), threading.Event(), threading.Event()
        submitted, errors = [], []
        def worker(*args, **kwargs):
            name = args[3].name
            submitted.append(name)
            if name == 'part0000':
                if not started.wait(5):
                    raise AssertionError('Second worker did not start')
                failure_seen.set()
                raise ValueError('Checkpoint synthetic part integrity failure')
            started.set()
            if not release.wait(5):
                raise AssertionError('Running upload did not drain')
            return original(*args, **kwargs)
        def run():
            try:
                self.archive(upload_workers=2)
            except Exception as exc:
                errors.append(exc)
        with patch.object(a, 'upload_part', worker):
            thread = threading.Thread(target=run)
            thread.start()
            try:
                self.assertTrue(failure_seen.wait(5))
                self.assertTrue(thread.is_alive())
                self.assertFalse((self.cell_dir() / 'COMPLETE.json').exists())
                self.assertEqual(set(submitted), {'part0000', 'part0001'})
            finally:
                release.set()
                thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], ValueError)
        self.assertFalse((self.cell_dir() / 'COMPLETE.json').exists())
        successful = next(p for p in self.api.uploads if p.endswith('/part0001'))
        self.assertEqual(self.api.uploads.count(successful), 1)
        self.archive(upload_workers=2)
        self.assertEqual(self.api.uploads.count(successful), 1)

    def test_worker_count_bounds_and_serial_mode(self):
        for workers in (0, 5):
            with self.assertRaisesRegex(ValueError, 'worker count'):
                self.archive(upload_workers=workers)
        self.assertEqual(self.archive(upload_workers=1)['upload_workers'], 1)

    def test_task_requires_36_verified_cells_and_persisted_exact_aggregate(self):
        self.cp, self.campaign = self.make_campaign(count=36)
        for cell in self.campaign['cells']:
            self.archive(cell=cell)
        aggregate = a.collect_task_receipt(self.root, 'vartrace', self.work)
        self.assertEqual((aggregate['status'], aggregate['verified_cells']), ('PASS', 36))
        self.assertEqual(a.verify_task_receipt(self.root, 'vartrace', self.work)['status'], 'PENDING')
        path = self.work / 'vartrace/CHECKPOINTS_RECEIPT.json'
        a.save(path, aggregate)
        self.assertEqual(a.verify_task_receipt(self.root, 'vartrace', self.work)['status'], 'PASS')
        aggregate['unique_checkpoint_bytes'] += 1
        a.save(path, aggregate)
        with self.assertRaisesRegex(ValueError, 'aggregate differs'):
            a.verify_task_receipt(self.root, 'vartrace', self.work)

    def test_missing_campaigns_pending_and_wrong_coverage_rejected(self):
        self.assertEqual(a.collect_task_receipt(self.root, 'igsm', self.work)['status'], 'PENDING')
        with self.assertRaisesRegex(ValueError, 'identity differs'):
            a.collect_task_receipt(self.root, 'vartrace', self.work)

    def test_restore_reassembles_parts_recreates_aliases_and_originals(self):
        self.archive()
        manifest = a.read(self.cell_dir() / 'MANIFEST.json')
        out = self.root / 'restored'
        receipt = r.restore_manifest(manifest, 'private/repo', out, self.root / 'restore-work', 'x', downloader=self.api.download)
        self.assertEqual((receipt['aliases'], receipt['unique_objects']), (3, 1))
        for name in manifest['objects'][0]['aliases']:
            self.assertEqual((out / name).read_bytes(), (Path(self.cell['run_dir']) / name).read_bytes())
        self.assertEqual((out / 'CAMPAIGN.json').read_bytes(), self.cp.read_bytes())
        self.assertEqual((out / 'run_manifest.json').read_bytes(), (Path(self.cell['run_dir']) / 'run_manifest.json').read_bytes())
        with self.assertRaises(FileExistsError):
            r.restore_manifest(manifest, 'private/repo', out, self.root / 'restore-work', 'x')

    def test_restore_bad_part_and_whole_hash_rejected(self):
        self.archive()
        manifest = a.read(self.cell_dir() / 'MANIFEST.json')
        def bad_download(url, target, size, sha, token):
            self.api.download(url, target, size, sha, token)
            Path(target).write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'Downloaded checkpoint part'):
            r.restore_manifest(manifest, 'private/repo', self.root / 'badpart', self.root / 'restore-work', 'x', downloader=bad_download)
        self.assertFalse((self.root / 'badpart').exists())
        r.restore_manifest(manifest, 'private/repo', self.root / 'badpart', self.root / 'restore-work', 'x', downloader=self.api.download)
        manifest['objects'][0]['bytes'] += 1
        with self.assertRaisesRegex(ValueError, 'Assembled full checkpoint'):
            r.restore_manifest(manifest, 'private/repo', self.root / 'badsize', self.root / 'restore-work2', 'x', downloader=self.api.download)

    def test_restore_cli_needs_receipt_only(self):
        self.archive()
        standalone = self.root / 'standalone/COMPLETE.json'
        proof = a.read(self.cell_dir() / 'RECEIPT_OFFHOST.json')
        standalone.parent.mkdir()
        standalone.write_bytes(self.api.revisions[proof['revision']][proof['path']])
        argv = ['restore', '--receipt', str(standalone), '--out', str(self.root / 'cli-restored'),
                '--work', str(self.root / 'cli-work')]
        with patch('sys.argv', argv), patch.dict(os.environ, {'HF_TOKEN': 'synthetic-token'}), \
                patch('huggingface_hub.HfApi', return_value=self.api), \
                patch.object(r.ARCHIVE.PIPELINE, 'download_readback', self.api.download), \
                contextlib.redirect_stdout(self.output):
            r.main()
        self.assertTrue((self.root / 'cli-restored/RESTORED.json').is_file())

    def test_restore_unsafe_names_paths_and_corrupt_provenance_rejected(self):
        self.archive()
        manifest = a.read(self.cell_dir() / 'MANIFEST.json')
        for mutation in ('alias', 'part', 'provenance'):
            altered = copy.deepcopy(manifest)
            if mutation == 'alias':
                altered['objects'][0]['aliases'][0] = '../checkpoint-final.pt'
            elif mutation == 'part':
                altered['objects'][0]['parts'][0]['path'] += '/../other'
            else:
                altered['provenance']['recipe.json']['sha256'] = 'f' * 64
            with self.assertRaises(ValueError):
                r.restore_manifest(altered, 'private/repo', self.root / mutation, self.root / ('work-' + mutation), 'x', downloader=self.api.download)


if __name__ == '__main__':
    unittest.main()
