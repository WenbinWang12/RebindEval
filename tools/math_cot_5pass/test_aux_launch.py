"""CPU checks for the H100 allocation boundary and worker handoff."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import dual_aux as aux
else:
    import dual_aux as aux


class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.cuda = Mock()
        self.cuda.device_count.return_value = 8
        self.cuda.get_device_name.return_value = "NVIDIA H100 80GB HBM3"

    def test_mask(self):
        for mask in ("6,7,2,3,4,5,0,1", ",".join(f"GPU-{i}" for i in range(8))):
            tokens = aux.devices(self.cuda, 8, mask)
            self.assertEqual(tokens, mask.split(","))
            with patch.object(aux.subprocess, "run", return_value=Mock(returncode=0)) as run:
                aux.launch(Path("/example"), tokens)
            self.assertCountEqual([c.kwargs["env"]["CUDA_VISIBLE_DEVICES"] for c in run.call_args_list],
                                  tokens)
            for call in run.call_args_list:
                self.assertEqual(call.args[0][-2:], ["worker", str(Path("/example"))])
        self.assertEqual(aux.devices(self.cuda, 8, None), list("01234567"))

    def test_reject_invalid_allocation(self):
        for mask in ("", "0,1", "0,1,2,3,4,5,6,6", "0,1,2,3,4,5,6,"):
            with self.assertRaises(ValueError):
                aux.devices(self.cuda, 8, mask)
        with self.assertRaises(ValueError):
            aux.devices(self.cuda, 1, None)
        self.cuda.get_device_name.return_value = "NVIDIA H200"
        with self.assertRaises(ValueError):
            aux.devices(self.cuda, 8, None)

    def test_failure_pauses_claims(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(aux.subprocess, "run", return_value=Mock(returncode=1)):
                with self.assertRaisesRegex(ValueError, "exit codes"):
                    aux.launch(root, ["0"])
            self.assertTrue((root / "PAUSE").is_file())
            self.assertFalse((root / "DONE.json").exists())


if __name__ == "__main__":
    unittest.main()
