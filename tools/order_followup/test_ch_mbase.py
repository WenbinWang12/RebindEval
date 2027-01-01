"""CPU checks of parts A to J on the Muon-pretrained bases: rates, binding, plans, the node loop and the rate check."""
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from tools.order_followup import ch_followup as fu, ch_mbase_report as mr

try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from tools.order_followup import ch_mbase as mb
    from tools.order_followup.ch_spectral_optim import Unrotated
    ch = mb.ch

REGISTERED = Path(__file__).resolve().parent / "registered_20261229"


def inputs(base):
    """The two registered files that a plan reads, in the layout of T and of a part's root."""
    t = base / "T"
    t.mkdir(parents=True)
    shutil.copyfile(REGISTERED / "training.json", t / "training.json")
    return t


def plan_of(base, t, size, part):
    """The plan of a part at a width, built as prepare builds it, without the data."""
    c = base / size / part / (size if part == "J" else "")
    c.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REGISTERED / "input_plan.json", c / "input_plan.json")
    with mb.width(size, part):
        build = mb.PARTS[part][0].build_plan
        plan = build(base / size / "F", t) if part in mb.EDITS else build(c, t, size) if part == "J" else build(c, t)
    ch.run.save(c / "plan.json", plan)
    return plan


@unittest.skipIf(torch is None, "needs PyTorch")
class Rates(unittest.TestCase):
    def test_native_rates_are_those_of_the_main_table(self):
        table = {"130m": (3e-5, 3e-4), "300m": (1e-5, 3e-4), "520m": (3e-6, 1e-4), "1.2b": (3e-6, 1e-4)}
        for size, (a, m) in table.items():
            for part in mb.PARTS:
                self.assertAlmostEqual(mb.real(size, part, "adamw", 1e-4) / a, 1, places=12)
                self.assertAlmostEqual(mb.real(size, part, "muon", 1e-3) / m, 1, places=12)

    def test_every_label_of_the_frozen_runners_has_a_rate(self):
        for size in mb.SIZES:
            for module in (mb.ch_spectral, mb.ch_rates):
                for e in module.jobs().values():
                    self.assertGreater(mb.real(size, "C", "adamw" if e["arm"] == "adamw" else "muon", e["lr"]), 0)
            for arm, lr in (*mb.ch_edit.CELLS, *mb.ch_edit_adamw.CELLS):
                self.assertIn(lr, mb.RATES[size][arm])
            with self.assertRaises(ValueError):
                mb.real(size, "F", "adamw", 4e-4)

    def test_the_ladders_reach_around_the_expected_match(self):
        for size in mb.SIZES:
            a, m = mb.RATES[size]["adamw"], mb.RATES[size]["muon"]
            self.assertTrue(a[1e-4] < a[2e-4] < a[3e-4] and m[3e-4] < m[5e-4] < m[1e-3])
            # The expected match is the first rate of part J. AdamW's upper two rates lie on its two sides,
            # and so do the lower two of Muon and of the update that keeps its singular values.
            match = {c: mb.real(size, "J", "adamw" if c == "adamw_at_muon" else "muon", v) for c, v in mb.FIRST[size].items()}
            self.assertTrue(a[2e-4] < match["adamw_at_muon"] < a[3e-4], size)
            self.assertTrue(m[3e-4] < match["muon_at_adamw"] < m[5e-4], size)
            self.assertTrue(all(m[3e-4] < match[c] for c in match if c != "adamw_at_muon"), size)
            self.assertEqual(set(mb.FIRST[size]), set(mb.ch_equal.FIRST[size]))


class Toy(torch.nn.Module if torch is not None else object):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.arange(12.).reshape(3, 4) / 10)
        self.b = torch.nn.Parameter(torch.ones(4))


def frozen_step(model, tr, opts, sched, *rest, **kwargs):
    """The order of ch.mixed.step_model without the forward pass."""
    for i, p in enumerate((model.w, model.b)):
        p.grad = torch.sin(torch.arange(p.numel(), dtype=torch.float32).reshape(p.shape) + tr + i)
    lrs = [o.param_groups[0]["lr"] for o in opts]
    for o in opts:
        o.step()
    for s in sched:
        s.step()
    return dict(lr=lrs[0], aux_lr=lrs[1])


@unittest.skipIf(torch is None, "needs PyTorch")
class Updates(unittest.TestCase):
    def train(self, kind, peak, rates=None, steps=6, part="F", size="300m"):
        torch.manual_seed(0)
        model = Toy()
        make = {"adamw": lambda: torch.optim.AdamW([model.w], lr=peak, betas=(.9, .95), eps=1e-8, weight_decay=0., foreach=False),
                "muon": lambda: Unrotated([model.w], lr=peak)}[kind]
        opts = (make(), torch.optim.AdamW([model.b], lr=3e-5, weight_decay=0.))
        sched = [torch.optim.lr_scheduler.LambdaLR(o, lambda i: (i + 1) / 6) for o in opts]
        rows = []
        with patch.object(ch.mixed, "step_model", frozen_step):
            if rates is None:
                rows = [ch.mixed.step_model(model, i, opts, sched) for i in range(steps)]
            else:
                with patch.object(mb, "RATES", {size: rates}), mb.rated(size, part):
                    rows = [ch.mixed.step_model(model, i, opts, sched) for i in range(steps)]
                self.assertIs(ch.mixed.step_model, frozen_step)
        return model, rows, opts

    def test_the_real_rate_acts_and_the_label_stays(self):
        for kind, label, rate in (("adamw", 2e-4, 4.7e-5), ("muon", 5e-4, 5.9e-5)):
            got, rows, opts = self.train(kind, label, {kind: {label: rate}})
            want, plain, _ = self.train(kind, rate)
            torch.testing.assert_close(got.w, want.w, rtol=1e-6, atol=0)
            self.assertTrue(torch.equal(got.b, want.b))
            for i, (r, p) in enumerate(zip(rows, plain)):
                self.assertEqual(r["lr"], label * ((i + 1) / 6))
                self.assertEqual((set(r["applied"]), r["aux_lr"]), ({kind}, p["aux_lr"]))
                self.assertAlmostEqual(r["applied"][kind] / p["lr"], 1, places=12)
            self.assertEqual(opts[0].param_groups[0]["initial_lr"], label)

    def test_equal_rates_change_nothing(self):
        for kind, label in (("adamw", 1e-4), ("muon", 1e-3)):
            got, want = self.train(kind, label, {kind: {label: label}})[0], self.train(kind, label)[0]
            self.assertTrue(torch.equal(got.w, want.w) and torch.equal(got.b, want.b))

    def test_part_j_moves_any_label(self):
        got, rows, _ = self.train("adamw", 3.21e-4, mb.RATES["300m"], part="J")
        self.assertAlmostEqual(rows[-1]["applied"]["adamw"] / 3.21e-5, 1, places=12)
        with self.assertRaises(ValueError):
            self.train("adamw", 3.21e-4, mb.RATES["300m"], part="F")

    def test_labels_return_after_a_failed_step(self):
        class Broken:
            def step(self):
                raise RuntimeError("stop")
        p = torch.nn.Parameter(torch.ones(2, 2))
        o = torch.optim.AdamW([p], lr=1e-4)
        torch.optim.lr_scheduler.LambdaLR(o, lambda i: 1.)
        with self.assertRaises(RuntimeError):
            mb.Applied(Broken(), [o], lambda kind, peak: peak / 10).step()
        self.assertEqual(o.param_groups[0]["lr"], 1e-4)


@unittest.skipIf(torch is None, "needs PyTorch")
class Plans(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        cls.t = inputs(cls.base)
        cls.plans = {(s, p): plan_of(cls.base, cls.t, s, p) for s in mb.SIZES for p in mb.PARTS}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_a_plan_is_the_frozen_one_and_its_base(self):
        counts = {"A": 16, "B": 16, "C": 56, "D": 32, "F": 20, "H": 104}
        for (size, part), plan in self.plans.items():
            m = plan["mbase"]
            self.assertEqual((m["size"], m["part"], m["scale"]["group"]), (size, part, size + "-muon"))
            self.assertEqual(m["scale"]["microbatch"], {"130m": 16, "300m": 16, "520m": 8, "1.2b": 4}[size])
            if part in counts:
                self.assertEqual(len(plan["jobs"]), counts[part])
            elif part in mb.EDITS:
                self.assertEqual((len(plan["units"]), plan["source"]), (4, mb.D(self.plans[size, "F"])))
            else:
                due = [e for e in plan["tasks"].values() if e["block"] in plan["default_blocks"]]
                self.assertEqual((len(due), plan["scale"]["group"]), (56 if size == "300m" else 20, size + "-muon"))
            if part == "A":
                self.assertEqual(plan["scale"]["base"], m["scale"]["base"])
        self.assertEqual(len({mb.D(p) for p in self.plans.values()}), len(self.plans))

    def test_the_rest_of_a_plan_does_not_change(self):
        for part in "BCDFH":
            module = mb.PARTS[part][0]
            frozen = module.build_plan(self.base / "300m" / part, self.t)
            self.assertEqual({k: v for k, v in self.plans["300m", part].items() if k != "mbase"}, frozen)

    def test_binding_is_undone(self):
        names = lambda: (ch.mixed.GROUP, ch.mixed.step_model, ch.sources.stage, ch.tt.checked, mb.ch_equal.FIRST, mb.ch_equal.time,
                         *[m.build_plan for m, _ in mb.PARTS.values()])
        before = names()
        for part in mb.PARTS:
            with self.assertRaises(KeyError), mb.width("520m", part):
                self.assertNotEqual(names(), before)
                raise KeyError
            self.assertEqual(names(), before)

    def test_a_runner_sees_the_base_of_its_width_only(self):
        seen = []
        real_stage = lambda g, arm: (seen.append(g), (Path("x"), mb.scale(g.split("-")[0])["base"]))[1]
        with patch.object(ch.sources, "stage", real_stage), mb.width("1.2b", "C"):
            self.assertEqual(ch.mixed.GROUP, "1.2b-muon")
            training = ch.tt.checked(self.t)
            self.assertEqual(ch.sources.stage(ch.mixed.GROUP, "base")[1], training["base"])
            with self.assertRaises(ValueError):
                ch.sources.stage("300m-adamw", "base")
        self.assertEqual(seen, ["1.2b-muon"])

    def test_waiting_in_part_j_leaves_the_worker(self):
        with mb.width("300m", "J"), self.assertRaises(mb.Waiting):
            mb.ch_equal.time.sleep(60)

    def test_stages(self):
        got = mb.stages(["130m", "300m", "520m"])
        self.assertEqual(got[:3], [(s, "J", ("core",)) for s in ("130m", "300m", "520m")])
        self.assertIn(("300m", "J", ("extra",)), got)
        self.assertNotIn(("130m", "J", ("extra",)), got)
        self.assertNotIn(("520m", "C", ("extra",)), got)
        self.assertEqual(len(mb.stages(["1.2b"], True)) - len(mb.stages(["1.2b"])), 1)
        with patch.dict(mb.os.environ, MBASE=str(self.base)):
            totals = [mb.finished(*s) for s in mb.stages(["300m"])]
            self.assertEqual(sum(b for _, b in totals), 56 + 4 + 4 + 20 + 16 + 32 + 56 + 16 + 104)
            self.assertEqual(sum(a for a, _ in totals), 0)
            self.assertEqual(sum(mb.finished(*s)[1] for s in mb.stages(["1.2b"])), 20 + 4 + 4 + 20 + 16 + 32 + 40 + 16 + 104)


@unittest.skipIf(torch is None, "needs PyTorch")
class Node(unittest.TestCase):
    """The loop of a node against a stand-in for the workers."""

    def loop(self, todo, worker, slots=3):
        said, idle, lock, count = [], set(), threading.Lock(), {s: 0 for s in todo}

        def run(cmd, gpu, log):
            stage = next(s for s in todo if mb.command("worker", *s) == cmd)
            with lock:
                code, text, n = worker(stage, gpu, count)
                count[stage] += n
            return code, text
        with patch.object(mb, "finished", lambda *s: (min(count[s], 2), 2)):
            threads = [threading.Thread(target=mb.drive, args=(g, g, slots, todo, Path("."), said.append, idle, lock, .01, run))
                       for g in range(slots)]
            for x in threads:
                x.start()
            for x in threads:
                x.join(20)
            self.assertFalse(any(x.is_alive() for x in threads))
        return count, said

    def test_every_stage_is_finished_in_order(self):
        todo = [("130m", "J", ("core",)), ("130m", "G", None), ("130m", "F", None)]
        seen = []

        def worker(stage, gpu, count):
            seen.append(stage[1])
            if stage[1] == "G" and count[todo[2]] < 2:
                return 0, "NOT READY x\n", 0
            return 0, "START x\nDONE x\n", 1
        count, said = self.loop(todo, worker)
        self.assertTrue(all(v >= 2 for v in count.values()))
        self.assertEqual(seen[0], "J")
        self.assertFalse([s for s in said if "not finished" in s])

    def test_a_stage_that_keeps_failing_is_left_and_the_others_go_on(self):
        todo = [("130m", "B", None), ("130m", "F", None)]
        count, said = self.loop(todo, lambda s, g, c: (1, "START x\nRuntimeError: no\n", 0) if s[1] == "B" else (0, "START x\n", 1))
        self.assertEqual((count[todo[0]], min(count[todo[1]], 2)), (0, 2))
        self.assertEqual(sum("FAILED" in s for s in said), 3 * mb.ATTEMPTS)
        self.assertEqual(sum("not finished: 130m-B" in s for s in said), 3)

    def test_the_node_stops_when_nobody_can_supply_a_run(self):
        todo = [("130m", "G", None)]
        count, said = self.loop(todo, lambda s, g, c: (0, "NOT READY x\n", 0))
        self.assertEqual(count[todo[0]], 0)
        self.assertEqual(sum("not finished: 130m-G" in s for s in said), 3)

    def test_command_lines_reach_the_frozen_modules(self):
        calls = []

        def fake(module):
            return lambda: calls.append((module.__name__.rsplit(".", 1)[1], sys.argv[1:], {k: mb.os.environ.get(k) for k in "BPWRGHIJ"}))
        used = [mb.ch_rates, mb.ch_equal, mb.ch_edit, mb.ch_spectral, mb.ch_swap]
        for m in used:
            p = patch.object(m, "main", fake(m))
            p.start()
            self.addCleanup(p.stop)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(mb.os.environ, MBASE=tmp):
            root = Path(tmp).resolve()
            mb.work("130m", "F", None)
            mb.work("130m", "J", ("core",))
            mb.work("130m", "G", None)
            mb.work("130m", "C", ("extra",))
            mb.work("130m", "D", ("core",))
            self.assertEqual(calls[0], ("ch_rates", ["worker"], dict(calls[0][2], R=str(root / "130m/F"))))
            self.assertEqual(calls[1][1], ["worker", "--blocks", "core", "--no-weights", "--size", "130m"])
            self.assertEqual(Path(calls[1][2]["J"]) / "130m", mb.root("130m", "J"))
            self.assertEqual((calls[2][2]["R"], calls[2][2]["G"]), (str(root / "130m/F"), str(root / "130m/G")))
            self.assertEqual(calls[3][1:], (["worker", "--blocks", "extra"], dict(calls[3][2], P=str(root / "130m/C"))))
            self.assertEqual(calls[4][1], ["worker", "--blocks", "core", "--no-weights"])


class Checks(unittest.TestCase):
    MBASE = dict(rates=dict(adamw=[[1e-4, 1e-5], [2e-4, 4.7e-5]], muon=[[1e-3, 3e-4], [5e-4, 5.9e-5]]))

    def test_rates_of_a_run(self):
        def rows(**peaks):
            return [dict(step=i, aux_lr=3e-5 * f, applied={k: v * f for k, v in peaks.items()}) for i, f in enumerate((.5, 1., .1), 1)]
        one, both, free = (dict(self.MBASE, part=p) for p in "FAJ")
        mr.check_applied(one, dict(arm="adamw", lr=2e-4), rows(adamw=4.7e-5), "x")
        mr.check_applied(one, dict(arm="p05", lr=5e-4), rows(muon=5.9e-5), "x")
        mr.check_applied(both, dict(arm="adamw"), rows(adamw=1e-5, muon=3e-4), "x")
        mr.check_applied(free, dict(arm="p1", lr=2e-4), rows(muon=6e-5), "x")
        for m, e, r in ((one, dict(arm="adamw", lr=2e-4), rows(adamw=2e-4)), (one, dict(arm="muon", lr=5e-4), rows(adamw=5.9e-5)),
                        (both, dict(arm="muon"), rows(muon=3e-4)), (free, dict(arm="muon", lr=2e-4), rows(muon=2e-4)),
                        (one, dict(arm="adamw", lr=2e-4), [dict(step=1, aux_lr=3e-5)])):
            with self.assertRaises(ValueError):
                mr.check_applied(m, e, r, "x")

    def test_first_round_and_accepted_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = Path(tmp)
            tasks = {"u-adamw_ref": dict(block="core", kind="reference"), "u-x": dict(block="core", kind="matched"),
                     "u-y": dict(block="core", kind="matched"), "v-x": dict(block="extra", kind="matched")}
            plan = dict(tasks=tasks)
            fu.save_json(c / "plan.json", plan)
            self.assertEqual(mr.core(c, "J"), ["u-adamw_ref", "u-x", "u-y"])
            fu.save_json(c / "tasks/u-x/match.json", dict(accepted=2, key="u-x-i2"))
            fu.save_json(c / "tasks/u-y/match.json", dict(accepted=None))
            for key in ("u-adamw_ref", "u-x-i1", "u-x-i2", "u-y-i1"):
                fu.save_json(c / "runs" / key / "done.json", dict(meta=dict(experiment=key)))
            self.assertEqual(mr.core(c, "J"), [])
            self.assertEqual(list(mr.finished_runs(c, "J", plan)), [("u-adamw_ref", "u-adamw_ref"), ("u-x-i2", "u-x-i2")])


if __name__ == "__main__":
    unittest.main()
