import tempfile
import unittest
from pathlib import Path

import torch

from tools.role_followup.lr_train import arm_id, displacement, recover_jsonl


class TrainingControlTests(unittest.TestCase):
    def test_registered_design_has_twelve_distinct_arms(self):
        arms = {
            arm_id(rotation, power, lr)
            for rotation, lrs in [(0, (1e-4, 3e-4, 1e-3)), (2, (3e-4,))]
            for lr in lrs
            for power in (0, .5, 1)
        }
        self.assertEqual(len(arms), 12)
        self.assertIn("k2-o23_lr3e-4_p0.5", arms)
        with self.assertRaises(ValueError):
            arm_id(2, .5, 1e-4)

    def test_displacement_uses_actual_parameter_differences(self):
        previous = [torch.tensor([.5, 0.]), torch.tensor([2., 4.])]
        params = [torch.tensor([3.5, 4.]), torch.tensor([2., 16.])]
        full, hidden = displacement(params, previous, torch.tensor([0]))
        self.assertEqual(full, 13.)
        self.assertEqual(hidden, 5.)

    def test_recovery_preserves_uncommitted_ledger_and_discards_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "ledger.jsonl"
            recovery = Path(directory) / "recovery"
            original = b'{"step":1}\n{"step":2'
            log.write_bytes(original)
            self.assertEqual(recover_jsonl(log, 1, recovery), [b'{"step":1}\n'])
            self.assertEqual(log.read_bytes(), b'{"step":1}\n')
            self.assertEqual((recovery / log.name).read_bytes(), original)
            with self.assertRaises(ValueError):
                recover_jsonl(log, 2, recovery)


if __name__ == "__main__":
    unittest.main()
