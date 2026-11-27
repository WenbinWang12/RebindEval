"""Acceptance tests use synthetic evidence only; never launch campaign processes."""
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch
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


if __name__ == '__main__':
    unittest.main()
