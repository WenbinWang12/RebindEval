"""Exercise the queue planner with synthetic training curves and conflicting dev scores."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

with patch.dict(sys.modules, {"fcntl": Mock()} if os.name == "nt" else {}):
    if __package__:
        from . import worker
    else:
        import worker


class PlannerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for job in worker.checks():
            self.finish(job)

    def finish(self, job, loss=0.5, *, first=0.5, last=None, dev=0.5):
        folder = self.root / "runs" / job["name"]
        folder.mkdir(parents=True)
        record = dict(job, steps=3 if job["smoke"] else 500,
                      dev_accuracy=dev, dev_nll=1 - dev)
        (folder / "COMPLETE.json").write_text(json.dumps(record), encoding="utf-8")
        if not job["smoke"]:
            values = [first] * 490 + [loss] * 9 + [loss if last is None else last]
            with (folder / "metrics.jsonl").open("w", encoding="utf-8") as f:
                for step, value in enumerate(values, 1):
                    print(json.dumps(dict(step=step, branch="main", train_loss=value)), file=f)

    def pending(self):
        _, jobs, rates = worker.plan(self.root)
        self.assertFalse(rates)
        self.assertTrue(jobs)
        self.assertTrue(all(j["mode"] == "tune" and j["seed"] == 20261222 for j in jobs))
        by_rate = {(j["optimizer"], j["lr"]): j for j in jobs}
        self.assertEqual(len(by_rate), len(jobs))
        return by_rate

    def check_formal(self, adamw, muon):
        stage, jobs, rates = worker.plan(self.root)
        self.assertEqual(stage, "formal")
        self.assertEqual(rates, dict(adamw=adamw, muon=muon))
        self.assertCountEqual(jobs, worker.formal(rates))

    def test_last_ten_training_losses_override_dev_and_last_step(self):
        jobs = self.pending()
        for arm, rates in {"adamw": [1e-6, 3e-6, 1e-5, 3e-5],
                           "muon": [3e-5, 1e-4, 3e-4, 1e-3]}.items():
            self.assertEqual(sorted(lr for name, lr in jobs if name == arm), rates)
        for key, job in jobs.items():
            if key in (("adamw", 3e-6), ("muon", 3e-4)):
                self.finish(job, 0.1, first=1.0, last=0.9, dev=0.1)
            else:
                self.finish(job, 0.2, first=0.0, last=0.1, dev=0.9)
        self.check_formal(3e-6, 3e-4)

    def test_only_adamw_needs_an_upper_neighbor(self):
        jobs = self.pending()
        self.assertEqual(len(jobs), 8)
        for key, job in jobs.items():
            self.finish(job, 0.1 if key in (("adamw", 3e-5), ("muon", 3e-4)) else 0.2)
        extra = self.pending()
        self.assertEqual(set(extra), {("adamw", 1e-4)})
        self.finish(extra["adamw", 1e-4], 0.3)
        self.check_formal(3e-5, 3e-4)

    def test_ties_use_lower_rate_even_with_worse_dev(self):
        for (arm, lr), job in self.pending().items():
            pair = {"adamw": (3e-6, 1e-5), "muon": (1e-4, 3e-4)}[arm]
            self.finish(job, 0.2 if lr in pair else 0.4, dev=0.9 if lr == pair[1] else 0.5)
        self.check_formal(3e-6, 1e-4)

    def test_low_and_high_extensions_are_independent(self):
        for key, job in self.pending().items():
            self.finish(job, 0.3 if key in (("adamw", 1e-6), ("muon", 1e-3)) else 0.5)
        jobs = self.pending()
        self.assertEqual(set(jobs), {("adamw", 3e-7), ("muon", 3e-3)})
        self.finish(jobs["adamw", 3e-7], 0.4)
        self.assertEqual(set(self.pending()), {("muon", 3e-3)})
        self.finish(jobs["muon", 3e-3], 0.2)
        next_jobs = self.pending()
        self.assertEqual(set(next_jobs), {("muon", 1e-2)})
        self.finish(next_jobs["muon", 1e-2], 0.4)
        self.check_formal(1e-6, 3e-3)

    def test_missing_and_nonfinite_train_loss_are_rejected(self):
        jobs = self.pending()
        for job in jobs.values():
            self.finish(job)
        path = self.root / "runs" / jobs["adamw", 1e-6]["name"] / "metrics.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        for last in ([], [json.dumps(dict(step=500, branch="main", train_loss=float("nan")))]):
            path.write_text("\n".join(lines[:-1] + last) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                worker.plan(self.root)

    def test_exhausted_grid_never_releases_formal_runs(self):
        for _ in range(5):  # Initial grid and four extensions.
            for job in self.pending().values():
                self.finish(job)  # Every tie favors the lowest tested rate.
        self.assertEqual(worker.plan(self.root), ("unresolved", [], {}))


if __name__ == "__main__":
    unittest.main()
