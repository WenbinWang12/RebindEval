"""Small integrity tests; no network, real data, model weights or GPUs."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
from import_inputs import unpack
from check_inputs import check, snapshot
import check_inputs
import export_inputs


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def archive(self, *, name="project/scripts/a.py", payload=b"original\n", expected=None, link=False):
        path = self.root / "inputs.tar.gz"
        row = {"path": "scripts/a.py", "bytes": len(payload),
               "sha256": expected or hashlib.sha256(payload).hexdigest()}
        manifest = json.dumps({"files": [row]}).encode()
        with tarfile.open(path, "w:gz") as tf:
            info = tarfile.TarInfo("INPUT_MANIFEST.json")
            info.size = len(manifest)
            tf.addfile(info, io.BytesIO(manifest))
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            if link:
                info.type = tarfile.SYMTYPE
                info.linkname = "../../outside"
                info.size = 0
                tf.addfile(info)
            else:
                tf.addfile(info, io.BytesIO(payload))
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def test_verified_import_and_no_overwrite(self):
        path, sha = self.archive()
        out = self.root / "new"
        unpack(path, out, sha)
        self.assertEqual((out / "project/scripts/a.py").read_bytes(), b"original\n")
        with self.assertRaises(FileExistsError):
            unpack(path, out, sha)

    def test_wrong_archive_hash_writes_nothing(self):
        path, _ = self.archive()
        out = self.root / "new"
        with self.assertRaises(ValueError):
            unpack(path, out, "0" * 64)
        self.assertFalse(out.exists())

    def test_path_traversal_rejected(self):
        path, sha = self.archive(name="../outside")
        with self.assertRaises(ValueError):
            unpack(path, self.root / "new", sha)
        self.assertFalse((self.root / "outside").exists())

    def test_link_rejected(self):
        path, sha = self.archive(link=True)
        with self.assertRaises(ValueError):
            unpack(path, self.root / "new", sha)

    def test_unlisted_member_rejected(self):
        path, sha = self.archive(name="project/scripts/other.py")
        with self.assertRaises(ValueError):
            unpack(path, self.root / "new", sha)

    def test_changed_payload_has_no_success_receipt(self):
        path, sha = self.archive(expected="0" * 64)
        out = self.root / "new"
        with self.assertRaises(ValueError):
            unpack(path, out, sha)
        self.assertFalse((out / "IMPORT_RECEIPT.json").exists())

    def test_missing_templates_fail_closed(self):
        report = check(self.root)
        self.assertEqual(report["status"], "FAIL")
        self.assertFalse(report["bootstrap_passed"])

    def test_runtime_source_dependencies_are_required_even_outside_campaign_lists(self):
        expected = {"data/rr_formal_v5/dev.jsonl", "data/rr_formal_v5/runner_v1/dev.jsonl",
                    "data/rr_formal_v5/train.jsonl", "data/rr_formal_v5/runner_v1/train_pool.jsonl",
                    "data/native80k/pool.jsonl"}
        self.assertEqual(set(check_inputs.RUNTIME_DATA), expected)
        self.assertEqual(export_inputs.RUNTIME_DATA, check_inputs.RUNTIME_DATA)
        report = check(self.root)
        for relative in expected:
            self.assertIn("Runtime source data missing: " + relative, report["problems"])
        out = self.root / "export"
        with self.assertRaisesRegex(ValueError, "Incomplete source export"):
            export_inputs.export(self.root, out, "a100-support")
        failure = json.loads((out / "EXPORT_FAILED.json").read_text())
        self.assertTrue(expected.issubset(failure["missing"]))
        self.assertFalse((out / "RECEIPT.json").exists())

    def test_changed_runtime_source_is_rejected_by_checker_and_exporter(self):
        relative = "data/rr_formal_v5/dev.jsonl"
        source = self.root / relative
        source.parent.mkdir(parents=True)
        source.write_bytes(b"changed source bytes\n")
        report = check(self.root)
        self.assertIn("Runtime source data changed: " + relative, report["problems"])
        out = self.root / "export"
        with self.assertRaisesRegex(ValueError, "Incomplete source export"):
            export_inputs.export(self.root, out, "a100-support")
        failure = json.loads((out / "EXPORT_FAILED.json").read_text())
        entry = next(row for row in failure["checks"] if row["path"] == relative)
        self.assertNotEqual(entry["actual"], entry["expected"])
        self.assertFalse((out / "RECEIPT.json").exists())

    def test_runtime_supplement_exports_only_required_original_payloads(self):
        source_root = self.root / "source"
        expected = {}
        for relative in export_inputs.RUNTIME_DATA:
            path = source_root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = (relative + " synthetic original\n").encode()
            path.write_bytes(payload)
            expected[relative] = hashlib.sha256(payload).hexdigest()
        # The pool's digest is supplied by the new source receipt, not an invented
        # frozen expected value. All four formal-file digests remain enforced.
        expected["data/native80k/pool.jsonl"] = None
        (source_root / "unrelated.txt").write_text("must not be transferred")
        out = self.root / "supplement"
        with patch.object(export_inputs, "RUNTIME_DATA", expected):
            export_inputs.export(source_root, out, "igsm-runtime-support")
        receipt = json.loads((out / "RECEIPT.json").read_text())
        self.assertEqual(receipt["archive_readback"], "PASS")
        self.assertEqual(receipt["files"], 5)
        manifest = json.loads((out / "INPUT_MANIFEST.json").read_text())
        self.assertEqual({row["path"] for row in manifest["files"]}, set(expected))
        self.assertEqual(len(manifest["template_checks"]), 4)
        archive = out / receipt["archive"]
        unpack(archive, self.root / "supplement-import", receipt["sha256"])
        for relative in expected:
            self.assertEqual((source_root / relative).read_bytes(),
                             (self.root / "supplement-import/project" / relative).read_bytes())

    def test_source_manifest_matches_frozen_loader(self):
        # Compare with the actual registered loader, including its aggregate-vs-raw
        # weight hash distinction, without importing torch or running model code.
        import ast
        source = Path(__file__).parents[2] / "tools/e4f_code/igsm/reuse/fantastic_loader.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ("_file_sha256", "snapshot_file_manifest")]
        scope = {"Path": Path, "hashlib": hashlib, "Any": object}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), scope)
        model = self.root / "model"
        model.mkdir()
        for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            (model / name).write_bytes(name.encode())
        self.assertEqual(snapshot(model), scope["snapshot_file_manifest"](model))


if __name__ == "__main__":
    unittest.main()
