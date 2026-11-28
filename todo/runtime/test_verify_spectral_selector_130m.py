"""CPU regressions for historical aggregate-table validation; fixtures are synthetic."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("verify_spectral_selector_130m.py")
spec = importlib.util.spec_from_file_location("historical_check", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


class HistoricalSelectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "E4CLR_DECISION.md"

    def fixture(self):
        rows = []
        for case, expected in check.KNOWN.items():
            rates = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2) if case.startswith("A/") else (
                1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
            for lr in rates:
                score = 70 if lr == expected else 20
                rows.append([case, lr, score + 2, score - 2, score, 95,
                             "best" if lr == expected else ""])
        return rows

    def write(self, rows):
        self.path.write_text("| case | lr | namex | bothx | score | G1 | note |\n"
                             "|---|---|---|---|---|---|---|\n" +
                             "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows) + "\n")

    def run_cli(self, rows, *args):
        self.write(rows)
        result = self.root / "result.json"
        process = subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), str(self.path),
                                  "--output", str(result), *map(str, args)],
                                 text=True, capture_output=True, check=False)
        return process, json.loads(result.read_text())

    def test_all_four_use_real_selector_and_emit_hashed_evidence(self):
        process, result = self.run_cli(self.fixture())
        self.assertEqual(process.returncode, 0, process.stderr + process.stdout)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["reproduced_lrs"], check.KNOWN)
        self.assertEqual(result["grid_points"], 20)
        self.assertEqual(result["selector"], check.evidence(check.DEFAULT_SELECTOR))
        self.assertEqual(result["mismatches"], [])

    def test_one_valid_case_cannot_claim_all_four(self):
        rows = self.fixture()[:5]
        process, result = self.run_cli(rows)
        self.assertEqual(process.returncode, 1)
        self.assertNotIn("ALL FOUR REPRODUCE", process.stdout)
        self.assertIn("expected exactly four cases", result["mismatches"][0])

    def test_truncated_or_duplicate_grid_is_rejected(self):
        for modification in ("truncated", "duplicate"):
            with self.subTest(modification=modification):
                rows = self.fixture()
                if modification == "truncated":
                    rows.pop()
                else:
                    rows[1] = rows[0][:]
                process, result = self.run_cli(rows)
                self.assertEqual(process.returncode, 1)
                self.assertEqual(result["status"], "FAIL")

    def test_nonfinite_and_invalid_values_cannot_pass(self):
        for column, value in ((1, float("nan")), (2, float("inf")), (4, float("nan")),
                              (5, float("inf")), (1, 0), (3, -1), (5, 101)):
            with self.subTest(column=column, value=value):
                rows = self.fixture()
                rows[0][column] = value
                process, result = self.run_cli(rows)
                self.assertEqual(process.returncode, 1)
                self.assertEqual(result["status"], "FAIL")

    def test_inconsistent_score_column_is_rejected(self):
        rows = self.fixture()
        rows[0][4] += 1
        process, result = self.run_cli(rows)
        self.assertEqual(process.returncode, 1)
        self.assertIn("score column", result["mismatches"][0])

    def test_disagreement_in_actual_selector_cannot_pass_rule_only(self):
        selector = self.root / "wrong_selector.py"
        selector.write_text("def decide(rows, rounds_used, max_extensions, neighbour):\n"
                            "    return {'best_lr': 1e-9, 'final': True, 'status': 'final',\n"
                            "            'edge': None, 'extend_lr': None}\n")
        process, result = self.run_cli(self.fixture(), "--selector", selector)
        self.assertEqual(process.returncode, 1)
        self.assertEqual(result["rule_lrs"], check.KNOWN)
        self.assertEqual(set(result["mismatches"]), set(check.KNOWN))

    def test_unmarked_or_unbracketed_winner_is_rejected(self):
        for modification in ("unmarked", "edge"):
            with self.subTest(modification=modification):
                rows = self.fixture()
                if modification == "unmarked":
                    for row in rows[:5]:
                        row[6] = ""
                else:
                    # Leave the recorded winner intact but put it at the low edge.
                    rows[0][1], rows[1][1] = 0.03, 0.1
                process, result = self.run_cli(rows)
                self.assertEqual(process.returncode, 1)
                self.assertIn("A/spectral_p05", result["mismatches"])


if __name__ == "__main__":
    unittest.main()
