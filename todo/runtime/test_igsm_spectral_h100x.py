"""CPU/filesystem orchestration tests; never invoke nvidia-smi or GPU programs."""
import importlib.util
import fcntl
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('spectral_runner', Path(__file__).with_name('igsm_spectral_h100x.py'))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class SpectralRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_task_priority_requires_both_complete_archived_results(self):
        acceptances = []
        for task, count in [('igsm', 72), ('vartrace', 36)]:
            directory = self.root / task
            result = {'task': task, 'status': 'PASS', 'acceptance_complete': True,
                      'complete': count, 'evaluations': 10 * count, 'spectra': count}
            for key, receipt, filename in [('package', 'offhost', 'OFFHOST_RECEIPT.json'),
                                          ('spectra_package', 'spectra_offhost', 'SPECTRA_OFFHOST_RECEIPT.json')]:
                result[key] = {'path': '/synthetic/' + key + '.zip', 'sha256': key + '-hash'}
                result[receipt] = {'private': True, 'readback_verified': True, 'revision': 'pinned',
                                   'file': key + '.zip', 'sha256': key + '-hash'}
                write(directory / filename, result[receipt])
            target = directory / 'ACCEPTANCE.json'
            write(target, result)
            acceptances.append(target)
        p.task_priority(acceptances)
        value = p.read(acceptances[1])
        value['acceptance_complete'] = False
        write(acceptances[1], value)
        with self.assertRaisesRegex(ValueError, 'not passed full acceptance'):
            p.task_priority(acceptances)
        value['acceptance_complete'] = True
        write(acceptances[1], value)
        receipt = acceptances[1].parent / 'SPECTRA_OFFHOST_RECEIPT.json'
        write(receipt, {'readback_verified': False})
        with self.assertRaisesRegex(ValueError, 'off-host result copy'):
            p.task_priority(acceptances)

    def test_missing_or_unregistered_selection_panel_fails_before_any_launch(self):
        template = self.root / 'CAMPAIGN.json'
        args = SimpleNamespace(root=self.root, template=template, size='130m')
        with patch.object(p, 'persistent', side_effect=lambda x: Path(x)):
            with self.assertRaises(FileNotFoundError):
                p.preflight(args)
            write(template, {'size': '130m'})
            with self.assertRaisesRegex(ValueError, 'lacks reviewed selection_panel'):
                p.preflight(args)
            write(template, {'size': '130m', 'selection_panel': {'path': '/missing/S', 'sha256': 'missing'},
                             'code_files': [], 'data_files': []})
            with self.assertRaisesRegex(ValueError, 'frozen in template'):
                p.preflight(args)
        self.assertEqual(sorted(x.name for x in self.root.iterdir()), ['CAMPAIGN.json'])

    def test_original_evaluator_root_is_read_without_importing_it(self):
        script = self.root / 'opfix.py'
        script.write_text('from pathlib import Path\nROOT = Path("/source/root")\nraise RuntimeError("must not execute")\n')
        self.assertEqual(p.evaluator_root(script), Path('/source/root'))

    def test_extension_rounds_are_bounded_and_malformed_decisions_rejected(self):
        cases = {case: {'status': 'final', 'extend_lr': None} for case in p.CASES}
        cases['M/spectral_p05'] = {'status': 'extend', 'extend_lr': 3e-5}
        decision = {'decision': cases, 'extend': {'M/spectral_p05': 3e-5},
                    'extension_rounds_used': 2, 'complete': False}
        self.assertEqual(p.extension_points(decision, 2), 'M/spectral_p05:3e-05')
        decision['extension_rounds_used'] = 3
        with self.assertRaisesRegex(ValueError, 'maximum of three'):
            p.extension_points(decision, 3)
        decision['extend'] = {}
        with self.assertRaisesRegex(ValueError, 'disagree'):
            p.extension_points(decision, 3)
        cases['M/spectral_p05'] = {'status': 'unresolved_edge_after_last_extension', 'extend_lr': None}
        decision['complete'] = True
        self.assertEqual(p.extension_points(decision, 3), '')

    def selection_fixture(self):
        cp = self.root / 'grid/CAMPAIGN.json'
        run = self.root / 'run'
        run.mkdir()
        checkpoint = run / 'checkpoint-0682.pt'
        checkpoint.write_bytes(b'synthetic checkpoint; no model tensors')
        write(run / 'run_manifest.json', {'checkpoint_reports': [{'step': 682, 'sha256': p.sha(checkpoint)}]})
        panel = self.root / 'panel.jsonl'
        items = [{'id': 'a'}, {'id': 'b'}, {'id': 'c'}, {'id': 'd'}]
        panel.write_text(''.join(json.dumps(x) + '\n' for x in items))
        cell = {'id': 'M-p05-lr', 'run_dir': str(run), 'steps': 682, 'source': 'M', 'main_lr': 3e-4}
        write(cp, {'cells': [cell], 'selection_panel': {'path': str(panel), 'sha256': p.sha(panel)}})
        records = [{'id': 'a', 'condition': 'namex', 'unit': 'n1', 'official_correct': True},
                   {'id': 'b', 'condition': 'namex', 'unit': 'n1', 'official_correct': True},
                   {'id': 'c', 'condition': 'namex', 'unit': 'n2', 'official_correct': False},
                   {'id': 'd', 'condition': 'bothx', 'unit': 'b1', 'official_correct': True}]
        result = {'status': 'pass', 'cell': cell['id'], 'source': 'M', 'main_lr': 3e-4,
                  'checkpoint_sha256': p.sha(checkpoint), 'panel_sha256': p.sha(panel),
                  'select_namex': 50.0, 'select_bothx': 100.0, 'selection_score': 75.0}
        output = cp.parent / 'S' / cell['id']
        def publish():
            output.mkdir(parents=True, exist_ok=True)
            (output / 'S.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in records))
            write(output / 'COMPLETE.json', result)
        return cp, cell, output, records, result, publish

    def test_s_result_checks_all_rows_checkpoint_and_unit_macro(self):
        cp, cell, output, records, result, publish = self.selection_fixture()
        publish()
        self.assertEqual(p.verify_s_result(cp, cell)['selection_score'], 75.0)
        result['select_namex'] = 200 / 3  # Item mean is incorrect for unequal-sized units.
        publish()
        with self.assertRaisesRegex(ValueError, 'unit-macro'):
            p.verify_s_result(cp, cell)
        result['select_namex'] = 50.0
        records.pop()
        publish()
        with self.assertRaisesRegex(ValueError, 'row coverage'):
            p.verify_s_result(cp, cell)

    def test_s_lane_locks_gpu_before_idle_check_and_preserves_checkpoint(self):
        cp, cell, output, _, _, publish = self.selection_fixture()
        runner = p.Runner.__new__(p.Runner)
        runner.args = SimpleNamespace(gpus=[0], python='synthetic-python', s_evaluator=Path('/original/eval_s_panel_opfix.py'))
        runner.stopped = threading.Event()
        runner.safety = lambda: None
        commands, usage = [], [2048, 0]
        locks = self.root / 'locks'
        locks.mkdir()
        def under_lock():
            with (locks / 'rr_surface_gpu0.lock').open('a') as contender:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def memory(*args, **kwargs):
            under_lock()
            return str(usage.pop(0))
        def command(argv, log, env):
            under_lock()
            commands.append((argv, env))
            publish()
        runner.command = command
        with patch.object(p, 'LOCK_ROOT', locks), patch.object(p.subprocess, 'check_output', side_effect=memory), patch.object(p.time, 'sleep'):
            runner.s_cell(cp, cell)
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0][1]['CUDA_VISIBLE_DEVICES'], '0')
        self.assertIn('/original/eval_s_panel_opfix.py', commands[0][0])
        self.assertEqual(p.read(output / 'STATUS.attempt1.json')['status'], 'complete')
        self.assertTrue((Path(cell['run_dir']) / 'checkpoint-0682.pt').exists())
        # A restart validates completion and never starts a second evaluator.
        runner.command = lambda *args: self.fail('unexpected repeated GPU evaluation')
        runner.s_cell(cp, cell)

    def test_s_failure_records_code_and_log_without_retry(self):
        cp, cell, output, _, _, _ = self.selection_fixture()
        runner = p.Runner.__new__(p.Runner)
        runner.args = SimpleNamespace(gpus=[0], python='synthetic-python', s_evaluator=Path('/original/eval_s_panel_opfix.py'))
        runner.stopped = threading.Event()
        runner.safety = lambda: None
        locks = self.root / 'locks'
        locks.mkdir()
        def command(argv, log, env):
            log.write_text('\n'.join(f'line{i}' for i in range(80)))
            raise p.CommandFailure(9, log)
        runner.command = command
        with patch.object(p, 'LOCK_ROOT', locks), patch.object(p.subprocess, 'check_output', return_value='0'):
            with self.assertRaises(p.CommandFailure):
                runner.s_cell(cp, cell)
        status = p.read(output / 'STATUS.attempt1.json')
        self.assertEqual((status['status'], status['returncode'], status['attempt']), ('failed', 9, 1))
        self.assertEqual(status['last_50_log_lines'], [f'line{i}' for i in range(30, 80)])
        self.assertTrue(runner.stopped.is_set())
        with self.assertRaisesRegex(ValueError, 'inspect before any retry'):
            runner.s_cell(cp, cell)


if __name__ == '__main__':
    unittest.main()
