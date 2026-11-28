"""Acceptance tests use synthetic evidence only; never launch campaign processes."""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

spec = importlib.util.spec_from_file_location('pipeline', Path(__file__).with_name('h100x_pipeline.py'))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def campaign(root, task='vartrace', complete=False):
    report = root / 'reports' / p.E4F / task / '1.2b/components/k2-o22'
    steps = list(range(68, 681, 68))
    steps[-1] = 682
    cells = [{'id': f'cell{i}', 'steps': 682, 'eval_steps': steps, 'source': 'adam', 'arm': f'arm{i}'} for i in range(36)]
    probes = ('M', 'G1', 'G2', 'CF', 'S') if task == 'vartrace' else ('M', 'G1', 'G2')
    identity = {'task': task, 'size': '1.2b', 'stage': 'components', 'block': 'k2-o22'}
    data = {'cells': cells, 'hosts': {'h100x': {}}, 'report_root': str(report), 'e4f': identity,
            'eval_root': str(report / 'evaluations'), 'probes': {probe: {'rows': 1} for probe in probes}}
    cp = report / 'CAMPAIGN.json'
    write(cp, data)
    digest = p.sha(cp)
    if complete:
        for cell in cells:
            cid = cell['id']
            write(report / 'workers' / cid / 'STATUS.json', {'status': 'complete', 'host_class': 'h100x',
                  'attempt': 1, 'campaign_sha256': digest})
            for step in steps:
                directory = report / 'evaluations' / cid / f'step{step:04d}'
                files = []
                for probe in probes:
                    if probe == 'S' and step != 682:
                        continue
                    fp = directory / (probe + '.jsonl')
                    write(fp, {'synthetic': True})
                    files.append({'name': fp.name, 'sha256': p.sha(fp)})
                write(directory / 'COMPLETE.json', {'status': 'pass', 'cell': cid, 'step': step,
                      'campaign_sha256': digest, 'files': files})
            spectra = root / 'reports' / (p.E4F + '_DW_SPECTRA') / task / '1.2b/components/k2-o22' / cid
            spectra.mkdir(parents=True)
            npz = spectra / 'DW_SIGMA.npz'
            npz.write_bytes(b'synthetic spectral payload')
            write(spectra / 'DW_SPECTRA.json', {'campaign_sha256': digest, 'step': 682, **identity,
                                              'cell': {'id': cid}, 'host_class': 'h100x',
                                              'sigma_file_sha256': p.sha(npz)})
    return report, data


def fake_proc(proc_root, pid, command, state='S', start=123):
    d = proc_root / str(pid)
    d.mkdir(parents=True)
    (d / 'stat').write_text(f'{pid} (python fake) ' + ' '.join([state] + ['0'] * 18 + [str(start)]))
    (d / 'cmdline').write_bytes(b'\0'.join(x.encode() for x in command) + b'\0')


def recovered_smoke(root):
    report = root / 'reports' / p.E4F / 'igsm/1.2b/smoke_h100x'
    cp = report / 'CAMPAIGN.json'
    write(cp, {'phase': 'SMOKE', 'cells': [{'id': cid} for cid in sorted(p.AUTHORIZED_SMOKE_CELLS)]})
    digest = p.sha(cp)
    amendment = root / 'AMENDMENT.md'
    amendment.write_text('Explicit operator authorization of the fixed smoke evaluation, attempt 3 only.\n')
    graph = root / 'GRAPH_CHECK.json'
    write(graph, {'status': 'PASS', 'networkx': '3.4.2', 'campaign_sha256': digest,
                 'limit_rows': 0, 'failures': [], 'panels': {
                     panel: {'rows': rows, 'stored_numeric_hash_matches': rows, 'builder_pass': rows}
                     for panel, rows in {'M': 256, 'G1': 256, 'G2': 576}.items()}})
    write(report / 'AUTHORIZED_ATTEMPT3.json', {
        'campaign_sha256': digest, 'allowed_attempt': 3, 'allowed_cells': sorted(p.AUTHORIZED_SMOKE_CELLS),
        'authorization': p.SMOKE_AUTHORIZATION, 'networkx_version': '3.4.2',
        'amendment_path': str(amendment), 'amendment_sha256': p.sha(amendment),
        'graph_preflight_path': str(graph), 'graph_preflight_sha256': p.sha(graph)})
    for cid in p.AUTHORIZED_SMOKE_CELLS:
        write(report / 'workers' / cid / 'STATUS.json', {
            'status': 'complete', 'attempt': 3, 'host_class': 'h100x', 'campaign_sha256': digest,
            'previous_attempts': [{'status': 'failed', 'attempt': n, 'campaign_sha256': digest} for n in (1, 2)]})
    write(report / 'SMOKE_SUMMARY.json', {'status': 'pass', 'host_class': 'h100x',
          'campaign_sha256': digest, 'cells': [{'cell': cid, 'ok': True} for cid in p.AUTHORIZED_SMOKE_CELLS]})
    return report, digest


class DownloadResponse:
    def __init__(self, status, headers, chunks):
        self.status_code, self.headers, self.chunks = status, headers, chunks

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_content(self, chunk_size):
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_campaign_is_pending_not_success(self):
        result = p.inspect(self.root, 'igsm')
        self.assertEqual(result['status'], 'PENDING')
        self.assertEqual(result['registered'], 0)
        self.assertEqual(len(result['pending']), 2)

    def test_failed_marker_is_never_bypassed(self):
        marker = self.root / 'reports' / p.E4F / 'chain.FAILED'
        marker.parent.mkdir(parents=True)
        marker.touch()
        self.assertEqual(p.inspect(self.root, 'igsm')['status'], 'FAIL')
        self.assertTrue(marker.exists())

    def test_full_acceptance_and_changed_or_missing_evidence(self):
        report, data = campaign(self.root, complete=True)
        result = p.inspect(self.root, 'vartrace')
        self.assertEqual(result['problems'], [])
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual([result[k] for k in ('complete', 'evaluations', 'final_complete', 'spectra')], [36, 360, 36, 36])
        target = report / 'evaluations/cell0/step0682/M.jsonl'
        original = target.read_bytes()
        target.write_text('changed')
        self.assertEqual(p.inspect(self.root, 'vartrace')['status'], 'FAIL')
        target.write_bytes(original)
        final = report / 'evaluations/cell0/step0682/COMPLETE.json'
        original = final.read_bytes()
        final.unlink()
        result = p.inspect(self.root, 'vartrace')
        self.assertEqual(result['status'], 'PENDING')
        self.assertEqual(result['final_complete'], 35)
        final.write_bytes(original)
        spectrum = self.root / 'reports' / (p.E4F + '_DW_SPECTRA') / 'vartrace/1.2b/components/k2-o22/cell0/DW_SPECTRA.json'
        raw = spectrum.read_bytes()
        for field in ('cell', 'task', 'size', 'stage', 'block', 'host_class'):
            value = json.loads(raw)
            value[field] = {'id': 'different-cell'} if field == 'cell' else 'different'
            write(spectrum, value)
            self.assertEqual(p.inspect(self.root, 'vartrace', False)['status'], 'FAIL', field)
        spectrum.write_bytes(raw)
        ev = p.read(final)
        ev['campaign_sha256'] = 'wrong campaign'
        write(final, ev)
        self.assertEqual(p.inspect(self.root, 'vartrace')['status'], 'FAIL')

    def test_campaign_identity_and_output_roots_must_match_expected_block(self):
        report, original = campaign(self.root)
        cp = report / 'CAMPAIGN.json'
        for field in ('task', 'size', 'stage', 'block'):
            value = json.loads(json.dumps(original))
            value['e4f'][field] = 'different'
            write(cp, value)
            self.assertEqual(p.inspect(self.root, 'vartrace')['status'], 'FAIL', field)
        for field in ('report_root', 'eval_root'):
            value = dict(original)
            value[field] = str(self.root / 'other')
            write(cp, value)
            self.assertEqual(p.inspect(self.root, 'vartrace')['status'], 'FAIL', field)

    def test_second_failure_reports_stage_code_and_last_50(self):
        report, _ = campaign(self.root)
        log = report / 'worker.log'
        log.write_text('\n'.join(f'line{i}' for i in range(80)))
        write(report / 'workers/cell0/STATUS.json', {'status': 'failed', 'attempt': 2,
              'previous_attempts': [{'attempt': 1, 'status': 'failed'}],
              'active_stage': 'eval', 'stages': [{'stage': 'eval', 'returncode': 9, 'log': str(log)}]})
        result = p.inspect(self.root, 'vartrace')
        failure = result['failures'][0]
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual((failure['stage'], failure['returncode'], failure['failed_attempts']), ('eval', 9, 2))
        self.assertTrue(failure['stop_after_twice'])
        self.assertEqual(failure['last_50_log_lines'], [f'line{i}' for i in range(30, 80)])

    def test_smoke_failure_is_reported_before_component_work(self):
        sp = self.root / 'reports' / p.E4F / 'igsm/1.2b/smoke_h100x/workers/smoke-cell/STATUS.json'
        write(sp, {'status': 'failed', 'attempt': 1, 'active_stage': 'train',
                   'stages': [{'stage': 'train', 'returncode': 7}]})
        result = p.inspect(self.root, 'igsm')
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual(result['failures'][0]['returncode'], 7)

    def test_authorized_recovered_smoke_retains_auditable_attempt_exception(self):
        report, digest = recovered_smoke(self.root)
        # Production pins the actual frozen campaign; synthetic bytes get their
        # own pinned hash, so this test exercises all other validation unchanged.
        with patch.object(p, 'AUTHORIZED_SMOKE_CAMPAIGN', digest):
            result = p.inspect(self.root, 'igsm')
        self.assertEqual(result['status'], 'PENDING')  # Formal work remains absent.
        self.assertEqual(result['problems'], [])
        self.assertEqual(len(result['attempt_exceptions']), 2)
        for exception in result['attempt_exceptions']:
            self.assertEqual(exception['scope'], 'smoke')
            self.assertEqual(exception['attempt'], 3)
            self.assertEqual(len(exception['previous_attempts']), 2)
            self.assertEqual(exception['authorization']['sha256'], p.sha(report / 'AUTHORIZED_ATTEMPT3.json'))

    def test_smoke_exception_rejects_missing_or_changed_evidence_and_later_attempts(self):
        report, digest = recovered_smoke(self.root)
        cid = sorted(p.AUTHORIZED_SMOKE_CELLS)[0]
        sp = report / 'workers' / cid / 'STATUS.json'
        receipt = report / 'AUTHORIZED_ATTEMPT3.json'
        summary = report / 'SMOKE_SUMMARY.json'
        mutations = [
            (sp, lambda x: x.update(attempt=4)),
            (sp, lambda x: x.update(status='failed')),
            (sp, lambda x: x.update(previous_attempts=[])),
            (sp, lambda x: x.update(campaign_sha256='other campaign')),
            (receipt, lambda x: x.update(allowed_attempt=4)),
            (receipt, lambda x: x.update(allowed_cells=[cid])),
            (receipt, lambda x: x.update(authorization='no actual authorization')),
            (receipt, lambda x: x.update(amendment_sha256='changed')),
            (receipt, lambda x: x.update(graph_preflight_sha256='changed')),
            (summary, lambda x: x.update(status='fail')),
            (summary, lambda x: x.update(campaign_sha256='other campaign')),
            (summary, lambda x: x['cells'][0].update(ok=False)),
        ]
        with patch.object(p, 'AUTHORIZED_SMOKE_CAMPAIGN', digest):
            for path, mutate in mutations:
                original = path.read_bytes()
                value = json.loads(original)
                mutate(value)
                write(path, value)
                self.assertEqual(p.inspect(self.root, 'igsm')['status'], 'FAIL', (path, value))
                path.write_bytes(original)
            original = receipt.read_bytes()
            receipt.unlink()
            self.assertEqual(p.inspect(self.root, 'igsm')['status'], 'FAIL')
            receipt.write_bytes(original)
            # Even a correctly rehashed partial preflight cannot qualify.
            graph = self.root / 'GRAPH_CHECK.json'
            value = p.read(graph)
            value['panels']['G2']['builder_pass'] = 575
            write(graph, value)
            value = p.read(receipt)
            value['graph_preflight_sha256'] = p.sha(graph)
            write(receipt, value)
            self.assertEqual(p.inspect(self.root, 'igsm')['status'], 'FAIL')
        self.assertEqual(p.inspect(self.root, 'igsm')['status'], 'FAIL')  # Unpinned campaign.

    def test_authorized_smoke_does_not_allow_third_formal_attempt(self):
        _, digest = recovered_smoke(self.root)
        report, _ = campaign(self.root, task='igsm', complete=True)
        sp = report / 'workers/cell0/STATUS.json'
        value = p.read(sp)
        value['attempt'] = 3
        write(sp, value)
        with patch.object(p, 'AUTHORIZED_SMOKE_CAMPAIGN', digest):
            result = p.inspect(self.root, 'igsm')
        self.assertEqual(result['status'], 'FAIL')
        self.assertTrue(any('cell0: failed or exceeded attempt limit' in x for x in result['problems']))

    def test_safety_pauses_launchers_only_and_detects_pid_reuse(self):
        proc = self.root / 'proc'
        root = self.root / 'project'
        cp = str(root / 'reports' / p.E4F / 'igsm/1.2b/components/k0-o22/CAMPAIGN.json')
        chain = str(self.root / 'e4f_chain_h100x.sh')
        keep = ['python', 'retention.py', '--mode', 'keep']
        work = ['python', 'retention.py', '--mode', 'work']
        fake_proc(proc, 11, keep)
        fake_proc(proc, 12, work)
        fake_proc(proc, 13, ['bash', chain, 'env'])
        fake_proc(proc, 14, ['python', '/derived/run_e1.py', '--campaign', cp])
        fake_proc(proc, 15, ['python', '/derived/worker_e1.py', '--campaign', cp])
        fake_proc(proc, 16, ['python', '/other/run_e1.py', '--campaign', '/elsewhere/reports/CAMPAIGN.json'])
        fake_proc(proc, 17, ['cat', chain])
        fake_proc(proc, 18, ['python', '/other.py', '/derived/run_e1.py', '--campaign', cp])
        receipt = self.root / 'LAUNCH.json'
        write(receipt, {'processes': {'keep': {'pid': 11, 'command': keep}, 'work': {'pid': 12, 'command': work},
                                     'igsm_chain': {'pid': 13, 'command': ['bash', chain, 'env']}}})
        calls = []
        self.assertIsNone(p.safety_check(root, receipt, proc, lambda *args: calls.append(args)))
        (proc / '11/cmdline').write_bytes(b'other_job\0')
        stopped = p.safety_check(root, receipt, proc, lambda *args: calls.append(args))
        self.assertEqual(set(calls), {(13, signal.SIGSTOP), (14, signal.SIGSTOP)})
        self.assertTrue(stopped['workers_left_running'])
        self.assertEqual(stopped['reasons'][0]['daemon'], 'keep')

    def test_retention_sentinel_stops_even_without_receipt(self):
        proc = self.root / 'proc'
        proc.mkdir()
        marker = self.root / 'reports' / p.E4F / 'RETENTION_H100X.FAILED.json'
        write(marker, {'error': 'copy failed'})
        stopped = p.safety_check(self.root, proc_root=proc, signal_fn=lambda *args: self.fail('unexpected signal'))
        self.assertEqual(stopped['status'], 'SAFETY_STOP')
        self.assertTrue(marker.exists())

    def test_dead_chain_is_failure_until_cells_and_evaluations_complete(self):
        receipt = self.root / 'chain.json'
        write(receipt, {'pid': 99999999, 'command': ['bash', '/chain.sh']})
        result = p.inspect(self.root, 'vartrace')
        p.check_chain(result, receipt, 'vartrace')
        self.assertEqual(result['status'], 'FAIL')
        result.update(status='PENDING', complete=36, evaluations=360)
        p.check_chain(result, receipt, 'vartrace')
        self.assertEqual(result['status'], 'PENDING')

    def test_rescore_requires_expected_cells_and_registered_row_counts(self):
        _, data = campaign(self.root)
        cells = {f"1.2b/k2-o22/{c['source']}/{c['arm']}":
                 {'step': 682, **{q + '/LALL': {'n': 1} for q in ('M', 'G1', 'G2')}} for c in data['cells']}
        value = {'scoring_conflicts': 0, 'cells': cells}
        p.verify_rescore(self.root, value)
        cells['1.2b/k2-o22/adam/arm0']['M/LALL']['n'] = 2
        with self.assertRaisesRegex(ValueError, 'registered row count'):
            p.verify_rescore(self.root, value)

    def test_package_rejects_zero_work_and_validates_manifest(self):
        check = {'units_not_reproduced': 0, 'scoring_conflicts': 0, 'cells': 36, 'evaluation_steps': 360,
                 'campaigns': {'vartrace/1.2b/components/k2-o22': {'packaged': 0, 'not_complete': []}}}
        write(self.root / 'part_h100x_check.json', check)
        with self.assertRaisesRegex(ValueError, 'missing full target'):
            p.verify_package(self.root, 'TEST', 'vartrace')
        check['campaigns']['vartrace/1.2b/components/k2-o22']['packaged'] = 36
        write(self.root / 'part_h100x_check.json', check)
        entries = {'h100x/e4f_components/tables/RESCORE_CHECK.json': json.dumps(check).encode()}
        for i in range(36):
            for probe in ('M', 'G1', 'G2'):
                path = f'h100x/e4f_components/reports/{p.E4F}/vartrace/1.2b/components/k2-o22/evaluations/cell{i}/step0682/{probe}.jsonl'
                entries[path] = b'{"synthetic":true}\n'
        manifest = {'files': [{'path': path, 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}
                              for path, payload in entries.items()]}
        def build():
            with zipfile.ZipFile(self.root / 'TEST_h100x.zip', 'w') as z:
                for path, payload in entries.items():
                    z.writestr('TEST/' + path, payload)
                z.writestr('TEST/h100x/MANIFEST.json', json.dumps(manifest))
        build()
        self.assertEqual(p.verify_package(self.root, 'TEST', 'vartrace')['scoring_conflicts'], 0)
        manifest['files'][0]['sha256'] = 'bad hash'
        build()
        with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
            p.verify_package(self.root, 'TEST', 'vartrace')

    def test_spectra_companion_requires_every_array_and_checks_exact_zip_bytes(self):
        report, data = campaign(self.root)
        digest = p.sha(report / 'CAMPAIGN.json')
        base = self.root / 'reports' / (p.E4F + '_DW_SPECTRA') / 'vartrace/1.2b/components/k2-o22'
        for cell in data['cells']:
            directory = base / cell['id']
            directory.mkdir(parents=True)
            npz = directory / 'DW_SIGMA.npz'
            npz.write_bytes(b'synthetic singular-value array: ' + cell['id'].encode())
            write(directory / 'DW_SPECTRA.json', {**data['e4f'], 'host_class': 'h100x', 'step': 682,
                  'cell': {'id': cell['id']}, 'campaign_sha256': digest, 'sigma_file_sha256': p.sha(npz)})
        npz = base / 'cell0/DW_SIGMA.npz'
        original = npz.read_bytes()
        npz.unlink()
        with self.assertRaises(FileNotFoundError):
            p.package_spectra(self.root, 'vartrace', self.root, 'TEST')
        npz.write_bytes(b'corrupt array')
        with self.assertRaisesRegex(ValueError, 'array hash differs'):
            p.package_spectra(self.root, 'vartrace', self.root, 'TEST')
        npz.write_bytes(original)
        package = p.package_spectra(self.root, 'vartrace', self.root, 'TEST')
        self.assertEqual((package['cells'], package['files'], package['testzip']), (36, 72, None))
        zp = Path(package['path'])
        with zipfile.ZipFile(zp) as archive:
            manifest = json.loads(archive.read('MANIFEST.json'))
            contents = {name: archive.read(name) for name in archive.namelist()}
        member = 'vartrace/1.2b/components/k2-o22/cell0/DW_SIGMA.npz'
        self.assertEqual(contents[member], original)
        self.assertEqual(manifest['campaigns']['k2-o22']['sha256'], digest)
        # Rebuilding keeps ZIP CRCs valid, but payload-hash verification catches tampering.
        contents[member] = b'tampered array in structurally valid ZIP'
        with zipfile.ZipFile(zp, 'w') as archive:
            for name, payload in contents.items():
                archive.writestr(name, payload)
        with self.assertRaisesRegex(ValueError, 'payload differs'):
            p.verify_spectra_package(zp, manifest)
        self.assertFalse(zp.with_suffix('.zip.tmp').exists())

    def test_both_result_archives_are_required_but_cannot_alone_accept(self):
        def initial():
            return {'package': {'path': 'results.zip', 'sha256': 'mainhash'},
                    'spectra_package': {'path': 'spectra.zip', 'sha256': 'spectrahash'}}

        def archived(package, repo, out, receipt_name, visibility='private'):
            receipt = {'repo': repo, 'file': Path(package['path']).name, 'sha256': package['sha256'],
                       'private': True, 'readback_verified': True, 'revision': 'pinned-revision'}
            p.save(Path(out) / receipt_name, receipt)
            return receipt

        result = initial()
        with patch.object(p, 'archive_package', side_effect=archived) as mock:
            p.archive_result_packages(result, 'owner/private-results', self.root)
        self.assertFalse(result['acceptance_complete'])
        self.assertTrue(result['result_archives_verified'])
        self.assertEqual(mock.call_count, 2)
        self.assertEqual(result['spectra_offhost'], p.read(self.root / 'SPECTRA_OFFHOST_RECEIPT.json'))

        def second_fails(package, repo, out, receipt_name, visibility='private'):
            if receipt_name.startswith('SPECTRA'):
                raise ValueError('Off-host archive download SHA256 differs')
            return archived(package, repo, out, receipt_name)

        result = initial()
        with patch.object(p, 'archive_package', side_effect=second_fails):
            with self.assertRaisesRegex(ValueError, 'download SHA256 differs'):
                p.archive_result_packages(result, 'owner/private-results', self.root)
        self.assertFalse(result['acceptance_complete'])
        self.assertIn('offhost', result)
        self.assertNotIn('spectra_offhost', result)

        def inconsistent(package, repo, out, receipt_name, visibility='private'):
            receipt = archived(package, repo, out, receipt_name)
            receipt['readback_verified'] = False
            p.save(Path(out) / receipt_name, receipt)
            return receipt

        result = initial()
        with patch.object(p, 'archive_package', side_effect=inconsistent):
            with self.assertRaisesRegex(ValueError, 'receipt missing or inconsistent'):
                p.archive_result_packages(result, 'owner/private-results', self.root)
        self.assertFalse(result['acceptance_complete'])


    def test_checkpoint_receipt_is_required_and_must_cover_exact_task(self):
        report, data = campaign(self.root)
        work = self.root / 'checkpoint-upload'
        result = {'result_archives_verified': True}
        # An old result-only acceptance must no longer be sufficient.
        result['acceptance_complete'] = True
        self.assertFalse(p.checkpoint_acceptance(result, self.root, 'vartrace', None))
        self.assertEqual(result['status'], 'LOCAL_CHECKS_PASS_PENDING_CHECKPOINT_ARCHIVE')
        self.assertFalse(p.checkpoint_acceptance(result, self.root, 'vartrace', work))
        self.assertEqual(result['checkpoint_archive']['archived_cells'], 0)

        receipt = {'status': 'PASS', 'task': 'vartrace', 'expected_cells': 36, 'archived_cells': 36,
                   'pending': [], 'campaigns': {'k2-o22': p.sha(report / 'CAMPAIGN.json')},
                   'receipts': [{'cell': cell['id'], 'receipt_sha256': 'a' * 64,
                                 'manifest_sha256': 'b' * 64, 'unique_checkpoint_bytes': 17}
                                for cell in data['cells']]}
        target = work / 'vartrace/CHECKPOINTS_RECEIPT.json'
        fake_module = SimpleNamespace(verify_task_receipt=Mock(return_value=receipt))
        with patch.object(p.importlib.util, 'module_from_spec', return_value=fake_module), \
                patch.object(p.importlib.util, 'spec_from_file_location',
                             return_value=SimpleNamespace(loader=SimpleNamespace(exec_module=lambda module: None))):
            with self.assertRaises(FileNotFoundError):
                p.checkpoint_acceptance(result, self.root, 'vartrace', work)
            self.assertFalse(result['acceptance_complete'])
            write(target, receipt)
            self.assertTrue(p.checkpoint_acceptance(result, self.root, 'vartrace', work))
            self.assertEqual(result['checkpoint_archive']['receipt_sha256'], p.sha(target))
            for key, replacement in [('archived_cells', 35), ('campaigns', {'k2-o22': 'c' * 64}),
                                     ('receipts', receipt['receipts'][:-1])]:
                bad = {**receipt, key: replacement}
                fake_module.verify_task_receipt.return_value = bad
                write(target, bad)
                with self.assertRaisesRegex(ValueError, 'exact registered task'):
                    p.checkpoint_acceptance(result, self.root, 'vartrace', work)
                self.assertFalse(result['acceptance_complete'])
            fake_module.verify_task_receipt.return_value = receipt
            write(target, {**receipt, 'archived_cells': 35})
            with self.assertRaisesRegex(ValueError, 'differs from verified coverage'):
                p.checkpoint_acceptance(result, self.root, 'vartrace', work)
            write(target, receipt)
            self.assertFalse(p.checkpoint_acceptance({}, self.root, 'vartrace', work))


    def test_pending_checkpoint_archive_exits_without_launching_next_task(self):
        result = {'status': 'PASS', 'task': 'igsm', 'registered': 72, 'complete': 72,
                  'final_complete': 72, 'evaluations': 720, 'spectra': 72}
        out = self.root / 'out'
        args = ['pipeline', '--root', str(self.root), '--task', 'igsm', '--out', str(out),
                '--package', '--archive-repo', 'private/repo', '--checkpoint-out', str(self.root / 'archive'),
                '--next-env', str(self.root / 'task02.env'), '--next-out', str(self.root / 'next'),
                '--launch-receipt', str(self.root / 'launch.json'), '--rescorer', str(self.root / 'rescore.py')]

        def archive_result(result, *args):
            result['result_archives_verified'] = True
            result['acceptance_complete'] = False

        with patch.object(p.sys, 'argv', args), patch.object(p, 'inspect', return_value=result), \
                patch.object(p, 'safety_check', return_value=None), patch.object(p, 'check_chain'), \
                patch.object(p, 'verify_package', return_value={}), patch.object(p, 'package_spectra', return_value={}), \
                patch.object(p, 'archive_result_packages', side_effect=archive_result), \
                patch.object(p.subprocess, 'run'), patch.object(p.subprocess, 'Popen') as launch, \
                patch.object(p.os, 'execv') as execute, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(p.main(), 2)
        launch.assert_not_called()
        execute.assert_not_called()
        accepted = p.read(out / 'ACCEPTANCE.json')
        self.assertFalse(accepted['acceptance_complete'])
        self.assertEqual(accepted['status'], 'LOCAL_CHECKS_PASS_PENDING_CHECKPOINT_ARCHIVE')
        self.assertFalse((out / 'TASK02_LAUNCH.json').exists())

    def early_next_args(self, out, extra=()):
        return ['pipeline', '--root', str(self.root), '--task', 'igsm', '--out', str(out), '--wait',
                '--package', '--archive-repo', 'owner/repo', '--archive-visibility', 'public',
                '--checkpoint-out', str(self.root / 'archive'),
                '--next-env', str(self.root / 'task02.env'), '--next-out', str(self.root / 'next'),
                '--launch-receipt', str(self.root / 'launch.json'), '--rescorer', str(self.root / 'rescore.py'), *extra]

    def run_early_next(self, out, extra=(), coverage='PENDING'):
        result = {'status': 'PASS', 'task': 'igsm', 'registered': 72, 'complete': 72,
                  'final_complete': 72, 'evaluations': 720, 'spectra': 72}
        write(self.root / 'launch.json', {'processes': {'igsm_chain': {'command': ['bash', '/frozen/chain.sh', 'igsm.env']}}})
        (self.root / 'reports' / p.E4F).mkdir(parents=True, exist_ok=True)

        def archive_result(result, *args):
            result['result_archives_verified'] = True
            result['acceptance_complete'] = False

        def acceptance(result, *args):
            result['checkpoint_archive'] = {'status': coverage, 'archived_cells': 22, 'expected_cells': 72}
            result['acceptance_complete'] = coverage == 'PASS'
            result['status'] = 'PASS' if coverage == 'PASS' else 'LOCAL_CHECKS_PASS_PENDING_CHECKPOINT_ARCHIVE'
            return result['acceptance_complete']

        procs = [SimpleNamespace(pid=4242), SimpleNamespace(pid=4343)]
        with patch.object(p.sys, 'argv', self.early_next_args(out, extra)), patch.object(p, 'inspect', return_value=result), \
                patch.object(p, 'safety_check', return_value=None), patch.object(p, 'check_chain'), \
                patch.object(p, 'verify_package', return_value={}), patch.object(p, 'package_spectra', return_value={}), \
                patch.object(p, 'archive_result_packages', side_effect=archive_result) as archived, \
                patch.object(p, 'checkpoint_acceptance', side_effect=acceptance), \
                patch.object(p.time, 'sleep', side_effect=AssertionError('should not wait')), \
                patch.object(p.subprocess, 'run'), patch.object(p.subprocess, 'Popen', side_effect=procs) as launch, \
                patch.object(p.os, 'execv') as execute, contextlib.redirect_stdout(io.StringIO()):
            p.main()
        return launch, execute, archived

    def test_early_next_launches_task02_and_checkpoint_finalizer(self):
        out = self.root / 'out'
        launch, execute, archived = self.run_early_next(out, ['--next-on-result-archive'])
        self.assertEqual(archived.call_args.args[3], 'public')
        self.assertEqual(launch.call_count, 2)
        chain_cmd, finalizer_cmd = launch.call_args_list[0].args[0], launch.call_args_list[1].args[0]
        self.assertEqual(chain_cmd, ['bash', '/frozen/chain.sh', str(self.root / 'task02.env')])
        self.assertIn('--finalize-checkpoint-acceptance', finalizer_cmd)
        self.assertEqual(finalizer_cmd[finalizer_cmd.index('--task') + 1], 'igsm')
        record = p.read(out / 'TASK02_LAUNCH.json')
        self.assertFalse(record['task01_acceptance_complete_at_launch'])
        self.assertEqual(record['task01_checkpoint_finalizer']['pid'], 4343)
        accepted = p.read(out / 'ACCEPTANCE.json')
        self.assertFalse(accepted['acceptance_complete'])
        self.assertTrue(accepted['task02_launched_before_checkpoint_archive'])
        next_cmd = execute.call_args.args[1]
        self.assertEqual(next_cmd[next_cmd.index('--task') + 1], 'vartrace')
        self.assertEqual(next_cmd[next_cmd.index('--archive-visibility') + 1], 'public')

    def test_full_acceptance_launch_spawns_no_finalizer_and_keeps_visibility(self):
        out = self.root / 'out'
        launch, execute, _ = self.run_early_next(out, ['--next-on-result-archive'], coverage='PASS')
        self.assertEqual(launch.call_count, 1)
        record = p.read(out / 'TASK02_LAUNCH.json')
        self.assertTrue(record['task01_acceptance_complete_at_launch'])
        self.assertNotIn('task01_checkpoint_finalizer', record)
        next_cmd = execute.call_args.args[1]
        self.assertEqual(next_cmd[next_cmd.index('--archive-visibility') + 1], 'public')

    def test_without_early_flag_pending_checkpoints_still_block_task02(self):
        out = self.root / 'out'
        with self.assertRaisesRegex(AssertionError, 'should not wait'):
            self.run_early_next(out)
        self.assertFalse((out / 'TASK02_LAUNCH.json').exists())

    def test_finalizer_requires_verified_results_and_completes_on_coverage(self):
        out = self.root / 'out'
        args = ['pipeline', '--root', str(self.root), '--task', 'igsm', '--out', str(out),
                '--checkpoint-out', str(self.root / 'archive'), '--finalize-checkpoint-acceptance']
        write(out / 'ACCEPTANCE.json', {'task': 'igsm', 'result_archives_verified': False})
        with patch.object(p.sys, 'argv', args), self.assertRaisesRegex(ValueError, 'verified result archives'):
            p.main()
        write(out / 'ACCEPTANCE.json', {'task': 'igsm', 'result_archives_verified': True,
                                        'task02_launched_before_checkpoint_archive': True})
        states = iter(['PENDING', 'PASS'])
        def acceptance(result, *args):
            state = next(states)
            result['checkpoint_archive'] = {'status': state, 'archived_cells': 72 if state == 'PASS' else 30, 'expected_cells': 72}
            result['acceptance_complete'] = state == 'PASS'
            result['status'] = 'PASS' if state == 'PASS' else 'LOCAL_CHECKS_PASS_PENDING_CHECKPOINT_ARCHIVE'
            return result['acceptance_complete']
        with patch.object(p.sys, 'argv', args + ['--wait']), patch.object(p, 'checkpoint_acceptance', side_effect=acceptance), \
                patch.object(p.time, 'sleep'), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(p.main(), 0)
        final = p.read(out / 'ACCEPTANCE.json')
        self.assertTrue(final['acceptance_complete'])
        self.assertEqual(final['status'], 'PASS')
        self.assertTrue(final['task02_launched_before_checkpoint_archive'])

    def test_archive_readback_resumes_exact_range_after_connection_drop(self):
        import requests
        payload = b'0123456789'
        destination = self.root / 'download.zip'
        getter = Mock(side_effect=[
            DownloadResponse(200, {'Content-Length': '10'},
                             [payload[:4], requests.ConnectionError('sensitive URL/token')]),
            DownloadResponse(206, {'Content-Range': 'bytes 4-9/10', 'Content-Length': '6'}, [payload[4:]])])
        with contextlib.redirect_stdout(io.StringIO()) as output:
            actual = p.download_readback('https://example.invalid/pinned/artifact', destination, len(payload),
                                         hashlib.sha256(payload).hexdigest(), 'test-secret',
                                         request_get=getter, sleep_fn=lambda _: None)
        self.assertEqual(actual.read_bytes(), payload)
        self.assertNotIn('Range', getter.call_args_list[0].kwargs['headers'])
        self.assertEqual(getter.call_args_list[1].kwargs['headers']['Range'], 'bytes=4-')
        self.assertNotIn('sensitive', output.getvalue())
        self.assertNotIn('test-secret', output.getvalue())
        self.assertFalse(destination.with_name('download.zip.partial').exists())

    def test_archive_readback_restarts_if_server_ignores_range(self):
        payload = b'0123456789'
        destination = self.root / 'download.zip'
        destination.with_name('download.zip.partial').write_bytes(payload[:4])
        getter = Mock(return_value=DownloadResponse(200, {'Content-Length': '10'}, [payload]))
        actual = p.download_readback('https://example.invalid/pinned/artifact', destination, len(payload),
                                     hashlib.sha256(payload).hexdigest(), 'test-secret', request_get=getter)
        self.assertEqual(getter.call_args.kwargs['headers']['Range'], 'bytes=4-')
        self.assertEqual(actual.read_bytes(), payload)  # Not old prefix + full body.

    def test_archive_readback_rejects_wrong_ranges_sizes_and_hashes(self):
        payload = b'0123456789'
        responses = [
            DownloadResponse(206, {'Content-Range': 'bytes 3-9/10'}, [payload[3:]]),
            DownloadResponse(206, {'Content-Range': 'bytes 4-9/11'}, [payload[4:]]),
            DownloadResponse(206, {'Content-Range': 'bytes 4-9/10', 'Content-Length': '7'}, [payload[4:]]),
            DownloadResponse(200, {'Content-Length': '9'}, [payload]),
            DownloadResponse(200, {'Content-Length': '10'}, [payload + b'overflow']),
            DownloadResponse(200, {'Content-Length': '10'}, [b'corruption']),
        ]
        for number, response in enumerate(responses):
            with self.subTest(number=number):
                destination = self.root / f'bad{number}.zip'
                destination.with_name(destination.name + '.partial').write_bytes(payload[:4])
                getter = Mock(return_value=response)
                with self.assertRaises(ValueError):
                    p.download_readback('https://example.invalid/pinned/artifact', destination, len(payload),
                                        hashlib.sha256(payload).hexdigest(), 'test-secret', request_get=getter)
                self.assertEqual(getter.call_count, 1)  # Integrity failures are not transport retries.
                self.assertFalse(destination.exists())

    def test_archive_readback_bounds_retries_and_preserves_partial_bytes(self):
        import requests
        payload = b'0123456789'
        destination = self.root / 'download.zip'
        getter = Mock(side_effect=[
            DownloadResponse(200, {'Content-Length': '10'}, [payload[:4]]),
            requests.ConnectionError('sensitive URL/token')])
        with contextlib.redirect_stdout(io.StringIO()) as output:
            with self.assertRaisesRegex(RuntimeError, 'retries exhausted') as error:
                p.download_readback('https://example.invalid/pinned/artifact', destination, len(payload),
                                    hashlib.sha256(payload).hexdigest(), 'test-secret', max_attempts=2,
                                    request_get=getter, sleep_fn=lambda _: None)
        self.assertEqual(getter.call_count, 2)
        self.assertEqual(destination.with_name('download.zip.partial').read_bytes(), payload[:4])
        self.assertFalse(destination.exists())
        self.assertNotIn('sensitive', output.getvalue() + str(error.exception))

    def test_archive_upload_requires_private_repository_and_pinned_readback(self):
        import huggingface_hub
        artifact = self.root / 'result.zip'
        artifact.write_bytes(b'verified archive bytes')
        package = {'path': str(artifact), 'bytes': artifact.stat().st_size, 'sha256': p.sha(artifact)}
        api = Mock(endpoint='https://hf-mirror.com')
        api.repo_info.return_value = SimpleNamespace(private=False)
        api.upload_file.return_value = SimpleNamespace(oid='a' * 40)
        with patch.dict(p.os.environ, {'HF_TOKEN': 'test-secret'}), \
                patch.object(huggingface_hub, 'HfApi', return_value=api), \
                patch.object(p, 'download_readback', return_value=artifact) as download:
            with self.assertRaisesRegex(ValueError, 'must already be private'):
                p.archive_package(package, 'owner/private-results', self.root)
            api.upload_file.assert_not_called()
            download.assert_not_called()
            api.repo_info.return_value = SimpleNamespace(private=True)
            receipt = p.archive_package(package, 'owner/private-results', self.root)
            self.assertIn('/resolve/' + 'a' * 40 + '/result.zip', download.call_args.args[0])
            self.assertTrue(download.call_args.args[0].startswith('https://hf-mirror.com/'))
            self.assertEqual(download.call_args.args[1], self.root / 'archive-readback' / ('a' * 40) / 'result.zip')
            self.assertEqual(download.call_args.args[2:4], (package['bytes'], package['sha256']))
            self.assertEqual(receipt['revision'], 'a' * 40)
            self.assertTrue(receipt['private'] and receipt['readback_verified'])
            self.assertEqual(p.read(self.root / 'OFFHOST_RECEIPT.json'), receipt)
            api.upload_file.return_value = SimpleNamespace(oid='main')
            download.reset_mock()
            with self.assertRaisesRegex(ValueError, 'immutable commit'):
                p.archive_package(package, 'owner/private-results', self.root)
            download.assert_not_called()

    def test_public_archive_requires_public_repository_and_records_visibility(self):
        import huggingface_hub
        artifact = self.root / 'result.zip'
        artifact.write_bytes(b'verified public archive bytes')
        package = {'path': str(artifact), 'bytes': artifact.stat().st_size, 'sha256': p.sha(artifact)}
        api = Mock(endpoint='https://hf-mirror.com')
        api.repo_info.return_value = SimpleNamespace(private=True)
        api.upload_file.return_value = SimpleNamespace(oid='b' * 40)
        with patch.dict(p.os.environ, {'HF_TOKEN': 'test-secret'}), \
                patch.object(huggingface_hub, 'HfApi', return_value=api), \
                patch.object(p, 'download_readback', return_value=artifact):
            with self.assertRaisesRegex(ValueError, 'must already be public'):
                p.archive_package(package, 'owner/results', self.root, visibility='public')
            api.upload_file.assert_not_called()
            api.repo_info.return_value = SimpleNamespace(private=False)
            receipt = p.archive_package(package, 'owner/results', self.root, visibility='public')
            self.assertEqual((receipt['private'], receipt['visibility']), (False, 'public'))
            self.assertTrue(p.receipt_visibility_ok(receipt))
            with self.assertRaisesRegex(ValueError, 'visibility must be'):
                p.archive_package(package, 'owner/results', self.root, visibility='internal')
        self.assertFalse(p.receipt_visibility_ok({'private': False}))
        self.assertFalse(p.receipt_visibility_ok({'private': None, 'visibility': 'public'}))
        self.assertTrue(p.receipt_visibility_ok({'private': True}))

    def test_h100x_packager_sanitizes_container_hostname_and_original_paths(self):
        # Load only the sanitizer and its constant dependencies, never the CLI.
        path = Path(__file__).parents[1] / 'packaging/make_e4f_components_pkg_h100x.py'
        tree = ast.parse(path.read_text())
        namespace = {'re': re, 'A': SimpleNamespace(profile='h100x')}
        names = {'PROFILES', 'P', 'REPL', 'ENTITY', 'HOSTID', 'H100X_HOSTID'}
        for node in tree.body:
            if ((isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id in names for target in node.targets))
                    or (isinstance(node, ast.FunctionDef) and node.name == 'clean')):
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
        current = '48054ad87e6cfb9cc1b16add6cfb7d96-taskrole1-0'
        future = 'a' * 32 + '-taskrole22-13'
        raw = json.dumps({'host': current, 'previous_host': future,
              'path': '/research/nfs_liu_1736/wang.21020/Muon_reasoning/results',
              'other_id': 'b' * 32, 'wandb_entity': 'example-account'})
        cleaned = json.loads(namespace['clean'](raw))
        self.assertEqual(cleaned, {'host': 'h100x-host', 'previous_host': 'h100x-host',
                         'path': '<ROOT>/results', 'other_id': 'b' * 32, 'wandb_entity': '<WANDB_ENTITY>'})


if __name__ == '__main__':
    unittest.main()
