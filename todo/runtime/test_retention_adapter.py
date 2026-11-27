"""Filesystem retention checks; no models, GPUs or campaign writes."""
import errno
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('retention', HERE / 'e4f_keep_spectra_h100x.py')
retention = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retention)


class RetentionTests(unittest.TestCase):
    def setUp(self):
        parent = Path('/gemini/user/private/RebindEval-assets/retention-tests')
        parent.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'source.pt'
        self.payload = b'weight bytes\0' * 4000
        self.source.write_bytes(self.payload)
        self.destination = self.root / 'kept/weights.pt'

    def test_copy_survives_evaluator_unlink(self):
        original = retention.copy_stream
        def copy_then_unlink(src, dst):
            self.assertFalse(self.destination.exists())
            original(src, dst)
            self.assertFalse(self.destination.exists())
            self.source.unlink()
        with patch.object(retention.os, 'link', side_effect=PermissionError(errno.EPERM, 'no hard links')):
            with patch.object(retention, 'copy_stream', side_effect=copy_then_unlink):
                receipt = retention.preserve(self.source, self.destination)
        self.assertEqual(receipt['method'], 'verified-copy')
        self.assertEqual(receipt['sha256'], hashlib.sha256(self.payload).hexdigest())
        self.assertEqual(self.destination.read_bytes(), self.payload)
        self.assertFalse(self.source.exists())

    def test_source_unlinked_between_open_and_link(self):
        def unlink_before_link(source, destination):
            Path(source).unlink()
            raise FileNotFoundError(errno.ENOENT, 'evaluator unlinked source')
        with patch.object(retention.os, 'link', side_effect=unlink_before_link):
            receipt = retention.preserve(self.source, self.destination)
        self.assertEqual(receipt['method'], 'verified-copy')
        self.assertEqual(receipt['sha256'], hashlib.sha256(self.payload).hexdigest())
        self.assertEqual(self.destination.read_bytes(), self.payload)
        self.assertFalse(self.source.exists())

    def test_interrupted_copy_not_published(self):
        def interrupted(src, dst):
            dst.write(src.read(50))
            raise OSError('disk write interrupted')
        with patch.object(retention.os, 'link', side_effect=OSError(errno.EXDEV, 'cross device')):
            with patch.object(retention, 'copy_stream', side_effect=interrupted):
                with self.assertRaises(OSError):
                    retention.preserve(self.source, self.destination)
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.destination.parent.iterdir()), [])
        self.assertEqual(self.source.read_bytes(), self.payload)

    def test_corrupted_copy_not_published(self):
        def corrupt(src, dst):
            src.read()
            dst.write(b'x' * len(self.payload))
        with patch.object(retention.os, 'link', side_effect=OSError(errno.EOPNOTSUPP, 'unsupported')):
            with patch.object(retention, 'copy_stream', side_effect=corrupt):
                with self.assertRaises(retention.RetentionFailure):
                    retention.preserve(self.source, self.destination)
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.destination.parent.iterdir()), [])

    def test_existing_retained_file_not_overwritten(self):
        self.destination.parent.mkdir()
        self.destination.write_bytes(b'already retained')
        with self.assertRaises(FileExistsError):
            retention.preserve(self.source, self.destination)
        self.assertEqual(self.destination.read_bytes(), b'already retained')

    def test_actual_persistent_filesystem_retention(self):
        receipt = retention.preserve(self.source, self.destination)
        self.assertIn(receipt['method'], ('hard-link', 'verified-copy'))
        self.source.unlink()
        self.assertEqual(self.destination.read_bytes(), self.payload)

    def test_source_mutation_fails_closed(self):
        original = retention.copy_stream
        def copy_and_mutate(src, dst):
            original(src, dst)
            self.source.write_bytes(b'changed source')
        with patch.object(retention.os, 'link', side_effect=PermissionError(errno.EPERM, 'no hard links')):
            with patch.object(retention, 'copy_stream', side_effect=copy_and_mutate):
                with self.assertRaises(retention.RetentionFailure):
                    retention.preserve(self.source, self.destination)
        self.assertFalse(self.destination.exists())

    def fixture_campaign(self):
        report = self.root / 'reports/RR_E4F_20261121'
        report.mkdir(parents=True)
        run = self.root / 'run'
        run.mkdir()
        (run / 'run_manifest.json').write_text(json.dumps({'status': 'pass', 'steps': 682}))
        (run / 'weights-0682.pt').write_bytes(self.payload)
        campaign = {'e4f': {'task': 'igsm', 'size': '1.2b', 'stage': 'components', 'block': 'k0-o22'},
                    'run_root': str(self.root / 'runs'),
                    'cells': [{'id': 'cell', 'steps': 682, 'run_dir': str(run), 'source': 'M', 'arm': 'all'}]}
        return report / 'CAMPAIGN.json', campaign

    def test_two_preservation_failures_stop_before_third(self):
        cp, campaign = self.fixture_campaign()
        with patch.object(retention, 'campaigns', return_value=[(cp, campaign)]):
            with patch.object(retention, 'preserve', side_effect=OSError('disk full')) as copy:
                retention.keep_round(self.root)
                with self.assertRaises(retention.RetentionFailure):
                    retention.keep_round(self.root)
                with self.assertRaises(retention.RetentionFailure):
                    retention.keep_round(self.root)
                self.assertEqual(copy.call_count, 2)

    def test_missing_weights_fail_without_false_done(self):
        cp, campaign = self.fixture_campaign()
        Path(campaign['cells'][0]['run_dir'], 'weights-0682.pt').unlink()
        with patch.object(retention, 'campaigns', return_value=[(cp, campaign)]):
            with self.assertRaises(retention.RetentionFailure):
                retention.keep_round(self.root)
        self.assertFalse((Path(campaign['run_root']) / '_export_keep/cell/DONE').exists())

    def test_fatal_marker_preserves_original_failure(self):
        report = self.root / 'reports/RR_E4F_20261121'
        report.mkdir(parents=True)
        with self.assertRaises(SystemExit) as first:
            retention.fatal(self.root, 'keep', 'first failure')
        self.assertEqual(first.exception.code, 1)
        with self.assertRaises(SystemExit):
            retention.fatal(self.root, 'work', 'second failure')
        marker = json.loads((report / 'RETENTION_H100X.FAILED.json').read_text())
        self.assertEqual(marker['error'], 'first failure')


if __name__ == '__main__':
    unittest.main()
