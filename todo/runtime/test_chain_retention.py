"""Reproduce the completed-cell retention race without launching campaign work."""
from pathlib import Path
import json
import os
import shlex
import socket
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class ChainRetentionTests(unittest.TestCase):
    def test_completed_cell_checkpoints_survive_without_keep_receipt(self):
        parent = Path('/gemini/user/private/RebindEval-assets/retention-tests')
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as directory:
            root = Path(directory)
            run = root / 'runs/cell'
            run.mkdir(parents=True)
            worker = root / 'reports/workers/cell'
            worker.mkdir(parents=True)
            (worker / 'STATUS.json').write_text(json.dumps({'status': 'complete'}))
            campaign = root / 'CAMPAIGN.json'
            campaign.write_text(json.dumps({'report_root': str(root / 'reports'),
                                            'cells': [{'id': 'cell', 'run_dir': str(run)}]}))
            # Evaluation has already unlinked weights-0682.pt. The three
            # checkpoint names are the only remaining model copies.
            expected = {name: b'final checkpoint bytes' for name in
                        ('checkpoint-0682.pt', 'checkpoint-best.pt', 'checkpoint-final.pt')}
            for name, contents in expected.items():
                (run / name).write_bytes(contents)
            chain = (HERE / 'e4f_chain_h100x.sh').read_text()
            body = chain[chain.index('prune_once() {'):chain.index('\nrun_driver() {')]
            script = root / 'invoke_cleanup.sh'
            script.write_text('set -eu\nlog() { :; }\nPY="${PYTHON_FOR_TEST}"\n' + body +
                              '\nprune_once "$1" "$2"\n')
            env = dict(os.environ, PYTHON_FOR_TEST=sys.executable)
            subprocess.run(['bash', str(script), str(campaign), str(root / 'RETENTION.jsonl')],
                           check=True, env=env)
            self.assertEqual({p.name: p.read_bytes() for p in run.iterdir()}, expected)
            self.assertFalse((root / 'RETENTION.jsonl').exists())

    def test_startup_preserves_and_refuses_existing_markers(self):
        parent = Path('/gemini/user/private/RebindEval-assets/retention-tests')
        parent.mkdir(parents=True, exist_ok=True)
        for marker_name in ('chain_another.FAILED', 'chain_test.FAILED', 'chain_test.DONE'):
            with self.subTest(marker=marker_name), tempfile.TemporaryDirectory(dir=parent) as directory:
                root = Path(directory)
                report = root / 'reports/RR_E4F_20261121'
                report.mkdir(parents=True)
                marker = report / marker_name
                marker.write_bytes(b'original evidence\n')
                env = root / 'test.env'
                env.write_text(f'R={shlex.quote(str(root))}\nHN={shlex.quote(socket.gethostname())}\n'
                               'HC=h100x\nNAME=test\nGPUS=0\nITEMS=()\n')
                result = subprocess.run(['bash', str(HERE / 'e4f_chain_h100x.sh'), str(env)],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual(marker.read_bytes(), b'original evidence\n')
                self.assertIn('CHAIN REFUSED', (report / 'chain_test.log').read_text())


if __name__ == '__main__':
    unittest.main()
