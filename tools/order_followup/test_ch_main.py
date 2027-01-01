"""CPU checks of part K: the rate rule, the registered design, the queue and the reading."""
import contextlib
import io
import json
import math
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools.order_followup import ch_equal_rule, ch_followup as fu, ch_main as k, ch_main_report as rep, ch_main_rule as rule

try:
    import torch
except ImportError:
    torch = None

# Displacement at a peak rate of 1e-4 and its exponent in the rate, for each hidden optimizer.
LAW = {"adamw": (25., .9), "muon": (6.5, .88), "p1": (7.1, .93)}
FAMILIES = [f"vt{i:02d}" for i in range(16)]


def law(arm, lr):
    c, a = LAW[arm]
    return c * (lr / 1e-4) ** a


def simulate(first, target, fn, pilot=None):
    """The search of one block against a displacement function, as ch_main.search runs it."""
    history, rate = [], rule.start_rate(first, pilot, target)
    for n in range(1, rule.MAX_RUNS + 1):
        history.append((rate, fn(rate)))
        if rule.within(history[-1][1], target):
            return history, n
        rate = rule.next_rate(history, target, first, pilot.get("exponent") if pilot else None)
        if rate is None:
            break
    return history, None


class Rule(unittest.TestCase):
    def test_registered_values(self):
        self.assertEqual((rule.TOLERANCE, rule.MAX_RUNS, rule.SPAN, rule.EXPONENT), (.02, 6, 3.0, .9))
        self.assertTrue(rule.within(101.9, 100) and rule.within(98.1, 100) and not rule.within(102.1, 100))

    def test_it_is_the_rule_of_part_j_until_a_rate_repeats(self):
        h = [(4e-4, 30.), (2e-4, 15.)]
        self.assertEqual(rule.next_rate(h, 24., 4e-4), ch_equal_rule.next_rate(h, 24., 4e-4))

    def test_a_run_outside_its_bracket_is_moved_once_more(self):
        # As in the search that part J lost at 300M: the third run falls below the first, and the rule repeats its rate.
        t = 52.
        h = [(2.33e-4, .975 * t)]
        h.append((rule.next_rate(h, t, 2.33e-4), 1.03 * t))
        r = ch_equal_rule.next_rate(h, t, 2.33e-4)
        h.append((r, .97 * t))
        self.assertTrue(rule.repeated(ch_equal_rule.next_rate(h, t, 2.33e-4), h))
        again = rule.next_rate(h, t, 2.33e-4)
        self.assertAlmostEqual(again, r * (1 / .97) ** (1 / rule.EXPONENT))
        self.assertEqual(rule.replay(2.33e-4, None, t, h), (None, False))
        self.assertEqual(rule.replay(2.33e-4, None, t, h + [(again, t)]), (4, True))

    def test_replay_finds_every_departure_from_the_rule(self):
        h, n = simulate(4e-4, 24., lambda r: 5. * (r / 1e-4) ** .8)
        self.assertEqual(rule.replay(4e-4, None, 24., h), (n, True))
        self.assertGreater(n, 1)
        self.assertEqual(rule.replay(4e-4, None, 24., h[:-1]), (None, False))
        self.assertEqual(rule.replay(4e-4, None, 24., h + [h[-1]]), (None, False))
        self.assertEqual(rule.replay(4.1e-4, None, 24., h), (None, False))
        self.assertEqual(rule.replay(4e-4, None, 24., [(r * 1.001 if i else r, d) for i, (r, d) in enumerate(h)]), (None, False))

    def test_an_unreachable_target_ends_the_search(self):
        h, n = simulate(4e-4, 24., lambda r: 7.)
        self.assertEqual((n, h[-1][0]), (None, 4e-4 * rule.SPAN))
        self.assertEqual(rule.replay(4e-4, None, 24., h), (None, True))

    def test_scatter_of_the_size_seen_in_part_j_loses_almost_no_search(self):
        rng, lost, runs = random.Random(1), 0, 0
        for _ in range(2000):
            a, off = rng.uniform(.8, 1.02), rng.uniform(.8, 1.25)

            def fn(r):
                return 24. * off * (r / 4e-4) ** a * math.exp(rng.gauss(0, .014))
            h, n = simulate(4e-4, 24., fn)
            pilot = dict(accepted=n, rate=h[-1][0], displacement=h[-1][1], exponent=rule.last_exponent(h)) if n else None
            other, m = simulate(4e-4, 24.3, fn, pilot)
            self.assertEqual(rule.replay(4e-4, pilot, 24.3, other), (m, True))
            lost += (n is None) + (m is None)
            runs += len(h) + len(other)
        self.assertLess(lost / 4000, .005)
        self.assertLess(runs / 4000, 2.2)


class Design(unittest.TestCase):
    def test_tasks(self):
        todo = k.tasks()
        self.assertEqual(len(todo), 80)
        self.assertEqual(sum(e["kind"] == "reference" for e in todo.values()), 32)
        self.assertEqual({b: (s["adamw"], s["muon"]) for b, s in k.BASES.items()},
                         {"300m-adamw": (1e-4, 1e-3), "1.2b-adamw": (3e-5, 3e-4), "300m-muon": (1e-5, 3e-4), "1.2b-muon": (3e-6, 1e-4)})
        self.assertEqual((k.NODES[0], k.NODES[-1], len(k.NODES), k.FIT), (62, 682, 21, .01))
        for base, s in k.BASES.items():
            # To reach the shorter distance of AdamW, Muon and p1 start under Muon's rate, and AdamW starts above its own.
            f = s["first"]
            self.assertTrue(f["p1_at_adamw"] < f["muon_at_adamw"] < s["muon"] and f["adamw_at_muon"] > s["adamw"], base)
            self.assertEqual(64 % s["micro"], 0)

    def test_plan_is_reproducible_and_survives_json(self):
        plan = k.build_plan()
        self.assertEqual(k.D(json.loads(json.dumps(plan))), k.D(k.build_plan()))
        self.assertEqual(plan["bases"]["1.2b-muon"]["base"]["repo"], "OptimizerStudy/muon_1.2b_4")
        with self.assertRaises(ValueError):
            k.checked(dict(plan, fit=.02))

    def test_order_of_work(self):
        names = k.order(dict(tasks=k.tasks(), pilot=k.PILOT), ["1.2b-muon", "300m-adamw"])
        self.assertEqual(len(names), 40)
        self.assertTrue(all(n.startswith("1.2b-muon") for n in names[:20]))
        self.assertTrue(all(n.endswith("_ref") for n in names[:8]))
        self.assertTrue(all(k.PILOT in n for n in names[8:11]))

    def test_the_fit_level(self):
        h = [dict(step=1), dict(step=2, monitor=.5), dict(step=3, monitor=.02), dict(step=4, monitor=.01), dict(step=5, monitor=.03)]
        self.assertEqual(k.reached(h, .01), (3, 4))
        self.assertEqual(k.reached(h, 1.), (None, 2))
        self.assertIsNone(k.reached(h, .001))


def panels(rate, rng):
    """Generations of one state with a given chance of a valid derivation on each panel."""
    out = {}
    for panel, n in rep.PANELS.values():
        out[panel] = [dict(id=f"{f}-{panel}-{i}", family_id=f, gold_answer=i, valid=bool(rng.random() < rate[panel]))
                      for f in FAMILIES for i in range(n // 16)]
    return out


class World:
    """Stands in for the GPU: displacement from a law, accuracy from a function of arm and displacement."""

    def __init__(self, root, plan, accuracy, fail=()):
        self.root, self.plan, self.accuracy, self.fail = root, plan, accuracy, set(fail)
        self.trained, self.read = [], []

    def train(self, root, plan, key, path, device, meta, **_):
        exp = meta["experiment"]
        if key in self.fail:
            raise ValueError("Invalid loss or missing gradient")
        far, log = law(exp["arm"], exp["lr"]) * (1 + .002 * len(exp["block"])), []
        for i in range(plan["steps"]):
            row = dict(step=i + 1, arm=exp["arm"], lr=exp["lr"] * plan["factor"][i], aux_lr=plan["aux_lr"] * plan["factor"][i])
            if i + 1 in plan["nodes"]:
                row.update(monitor=.1 * math.exp(-(i + 1) / 120), displacement=far * ((i + 1) / 682) ** .5)
            log.append(row)
        log[-1]["displacement"] = far
        crossing = k.reached(log, plan["fit"])
        for name in ("before.pt", "after.pt", k.WEIGHTS):
            (path / name).write_bytes(b"x")
        self.trained.append(key)
        return dict(displacement=dict(norm=far), curve=[[r["step"], r["monitor"], r["displacement"]] for r in log if "monitor" in r],
                    crossing=list(crossing), states=dict(final=682, before=crossing[0], after=crossing[1]), metrics=log, seconds=1.)

    def read_run(self, data, path, plan, key, exp, device, keep):
        if (path / "read.json").exists():
            return
        result = k.ch.run.load(path / "done.json")["result"]
        for state, step in result["states"].items():
            rng = np.random.default_rng([len(self.read), step])
            rate = self.accuracy(exp["arm"], result["displacement"]["norm"], state, exp["base"])
            k.ch.run.save(path / f"read_{state}.json.gz", dict(receipt=k.D([k.D(plan), key, state, step]), key=key, state=state, step=step,
                                                              panels=panels(rate, rng)))
        k.ch.run.save(path / "read.json", dict(plan=k.D(plan), key=key, states=result["states"]))
        self.read.append(key)
        k.diet(path, not keep)


@contextlib.contextmanager
def queue(world):
    """ch_main.worker without a GPU, without fcntl and with the runs of ``world``."""
    fake = SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *_: None)
    gpu = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None))
    with patch.dict(sys.modules, fcntl=fake, **({} if torch else {"torch": gpu})), patch.object(k, "train", world.train), \
            patch.object(k, "read_run", world.read_run), patch.object(k.ch.run, "setup", lambda: "cpu"), \
            patch.object(k, "stamped", lambda: dict(gpu="none")), patch.object(k.time, "sleep", lambda _: None), \
            patch.object(k.gc, "collect", lambda: None), \
            contextlib.redirect_stdout(io.StringIO()) as text:
        yield text


def make(root, accuracy, bases=None, fail=()):
    plan = k.build_plan()
    k.ch.run.save(root / "plan.json", plan)
    world = World(root, plan, accuracy, fail)
    with queue(world) as text:
        k.worker(root, plan, list(bases or k.BASES), True)
    return plan, world, text.getvalue()


def report(root, out):
    with patch.object(sys, "argv", ["r", "--root", str(root), "--out", str(out)]), contextlib.redirect_stdout(io.StringIO()) as text:
        rep.main()
    return json.loads((out / "readout.json").read_text()), text.getvalue()


def flattening(arm, far, state, base):
    """Muon loses 20 points at any distance. The other two lose nothing."""
    return dict(M=.97, G1=.93, G2=.25 if arm == "muon" else .45)


def distance(arm, far, state, base):
    """Every optimizer loses with its displacement alone, 15 points for a factor of two."""
    return dict(M=.97, G1=.93, G2=.60 - .15 * math.log2(far / 2.))


class Queue(unittest.TestCase):
    def test_all_tasks_end_and_only_accepted_runs_are_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan, world, text = make(root, flattening)
            self.assertIn("No remaining unlocked tasks", text)
            matches = {n: k.ch.run.load(root / "tasks" / n / "match.json") for n, e in plan["tasks"].items() if e["kind"] == "matched"}
            self.assertEqual(len(matches), 48)
            self.assertTrue(all(m["accepted"] and abs(m["ratio"] - 1) <= .02 for m in matches.values()))
            self.assertEqual(sorted(world.read), sorted([n for n, e in plan["tasks"].items() if e["kind"] == "reference"]
                                                        + [m["key"] for m in matches.values()]))
            self.assertEqual(len(set(world.trained)), len(world.trained))
            # End points are kept on the 300M bases and for accepted runs only. Nothing else is left.
            kept = {p.parent.name for p in root.glob("runs/*/" + k.WEIGHTS)}
            self.assertEqual(kept, {r for r in world.read if r.startswith("300m")})
            self.assertFalse(list(root.glob("runs/*/before.pt")) + list(root.glob("runs/*/after.pt")))
            # A second worker finds nothing to do.
            again = World(root, plan, flattening)
            with queue(again):
                k.worker(root, plan, list(k.BASES), True)
            self.assertEqual(again.trained + again.read, [])

    def test_a_run_that_was_trained_but_not_read_is_taken_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, plan = Path(tmp), k.build_plan()
            world = World(root, plan, flattening)
            real = world.read_run

            def dies(*a):
                raise OSError("node lost")
            world.read_run = dies
            with queue(world), self.assertRaises(OSError):
                k.worker(root, plan, ["300m-adamw"], True)
            world.read_run = real
            with queue(world):
                k.worker(root, plan, ["300m-adamw"], True)
            self.assertEqual(len(set(world.trained)), len(world.trained))
            self.assertEqual(len(world.read), 20)

    def test_a_failed_reference_closes_its_searches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = "300m-muon-k2-o21-adamw_ref"
            plan, world, text = make(root, flattening, ["300m-muon"], fail=[bad])
            self.assertTrue((root / "runs" / bad / "diverged.json").exists())
            for cell in ("muon_at_adamw", "p1_at_adamw"):
                m = k.ch.run.load(root / "tasks" / f"300m-muon-k2-o21-{cell}" / "match.json")
                self.assertEqual((m["accepted"], m["history"]), (None, []))
            self.assertIn("No remaining unlocked tasks", text)


class Reading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.at = Path(cls.tmp.name)
        cls.plan, cls.world, _ = make(cls.at / "flat", flattening)
        cls.flat, cls.text = report(cls.at / "flat", cls.at / "flat_out")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_a_cost_of_flattening_is_read_as_such(self):
        got = self.flat["together"]
        self.assertEqual(got["reading"], "flattening")
        self.assertEqual([got["predictions"][x]["word"] for x in ("K1", "K3")], ["supported"] * 2)
        self.assertEqual([got["predictions"][x]["fit"] for x in ("K1", "K3")], ["holds at equal fit"] * 2)
        self.assertNotEqual(got["predictions"]["K2"]["word"], "supported")
        self.assertIn("FOUR BASES TOGETHER (registered) -> flattening", self.text)

    def test_contrasts_equal_direct_counts(self):
        plan, per = self.plan, []
        for base in plan["bases"]:
            diff = []
            for block in plan["blocks"]:
                rate = []
                for cell in ("muon_at_adamw", "adamw_ref"):
                    name = f"{base}-{block}-{cell}"
                    if cell != "adamw_ref":
                        name = k.ch.run.load(self.at / "flat/tasks" / name / "match.json")["key"]
                    rows = k.ch.run.load(self.at / "flat/runs" / name / "read_final.json.gz")["panels"]["G2"]
                    rate.append(100 * sum(r["valid"] for r in rows) / 768)
                diff.append(rate[0] - rate[1])
            per.append(np.mean(diff))
            self.assertAlmostEqual(self.flat["bases"][base]["contrasts"][rep.NEAR]["Rebind"]["mean"], per[-1])
        self.assertAlmostEqual(self.flat["together"]["contrasts"][rep.NEAR]["Rebind"]["mean"], np.mean(per))

    def test_splits_add_up(self):
        for block in (*self.flat["bases"].values(), self.flat["together"]):
            for name in rep.SPLITS:
                self.assertAlmostEqual(sum(v["mean"] for v in block["splits"][name].values()), block["splits"]["native"]["mean"])

    def test_equal_fit_is_interpolated_in_the_log_loss(self):
        store = fu.Store(self.at / "flat")
        name = "300m-adamw-k0-o21-adamw_ref"
        e = self.plan["tasks"][name]
        run, _ = rep.read_run(store, self.plan, name, dict({x: e[x] for x in k.TASK}, lr=e["lr"]), None)
        # The loss of these runs is .1 exp(-step / 120), which is .01 at step 120 ln 10.
        self.assertAlmostEqual(run["fit"]["step"], 120 * math.log(10))
        self.assertEqual((run["states"]["before"], run["states"]["after"]), (248, 279))

    def test_an_incomplete_base_is_not_read(self):
        name = "1.2b-muon-k2-o22-p1_at_adamw"
        path = self.at / "flat/tasks" / name / "match.json"
        raw = path.read_bytes()
        try:
            path.unlink()
            got, text = report(self.at / "flat", self.at / "part_out")
        finally:
            path.write_bytes(raw)
        self.assertEqual(got["bases"]["1.2b-muon"], dict(complete=False, missing=[name]))
        self.assertNotIn("together", got)
        self.assertIn("1.2b-muon NOT COMPLETE, not read.", text)
        self.assertFalse((self.at / "part_out/1.2b-muon").exists() or (self.at / "part_out/contrasts.csv").exists())

    def test_a_rate_that_the_rule_does_not_give_stops_the_report(self):
        name = "300m-adamw-k0-o22-adamw_at_muon"
        path = self.at / "flat/tasks" / name / "match.json"
        raw, m = path.read_bytes(), k.ch.run.load(path)
        done = self.at / "flat/runs" / m["key"] / "done.json"
        kept, d = done.read_bytes(), k.ch.run.load(done)
        m["history"][-1]["rate"] = m["rate"] = d["meta"]["experiment"]["lr"] = m["rate"] * 1.001
        m["exponent"] = rule.last_exponent([(h["rate"], h["displacement"]) for h in m["history"]])
        try:
            k.ch.run.save(path, m)
            k.ch.run.save(done, d)
            with self.assertRaisesRegex(ValueError, "do not follow the registered rule"):
                report(self.at / "flat", self.at / "bad_out")
        finally:
            path.write_bytes(raw)
            done.write_bytes(kept)

    def test_words(self):
        def r(mean, half, minus):
            return dict(Rebind=dict(mean=mean, lo95=mean - half, hi95=mean + half), Rebind_minus_Seen=dict(mean=minus))
        low, none, unfit = r(-8, 3, -7), r(-1, 3, -1), r(-8, 3, 2)
        base = {rep.NATIVE: low, rep.NEAR: low, rep.AWAY: low, rep.FLAT: low}
        for change, said in (({}, "distance and flattening"), ({rep.AWAY: none}, "flattening"), ({rep.NEAR: none}, "distance"),
                             ({rep.FLAT: none}, "distance and another property of Muon"),
                             ({rep.FLAT: none, rep.AWAY: none}, "another property of Muon"),
                             ({rep.NEAR: none, rep.AWAY: none}, "not separated"), ({rep.NATIVE: none}, "no native gap to explain"),
                             ({rep.NEAR: unfit}, "distance"), ({rep.FLAT: None}, "not readable")):
            self.assertEqual(rep.reading({**base, **change}), said)
        self.assertEqual(rep.word({rep.NEAR: unfit}, rep.NEAR), rep.ONLY)
        self.assertEqual(rep.word({rep.NEAR: r(8, 3, 7)}, rep.NEAR), "contradicted")

    def test_blocks_that_are_missing_do_not_enter(self):
        blocks = list(k.BLOCKS)
        weights = rep.draws(blocks)
        x = np.zeros((3, 16, 4)) - 5.
        got = rep.measure_all([{rep.NEAR: (x, blocks[1:])}], blocks, weights)[rep.NEAR]
        for x in ("mean", "lo95", "hi95"):
            self.assertAlmostEqual(got["Rebind"][x], -5.)
        self.assertEqual(rep.measure_all([{rep.NEAR: (np.zeros((2, 16, 4)), blocks[2:])}], blocks, weights), {})


class Distance(unittest.TestCase):
    def test_a_loss_with_distance_is_read_as_such(self):
        with tempfile.TemporaryDirectory() as tmp:
            make(Path(tmp) / "far", distance)
            got, _ = report(Path(tmp) / "far", Path(tmp) / "out")
        self.assertEqual(got["together"]["reading"], "distance")
        self.assertEqual(got["together"]["predictions"]["K2"]["word"], "supported")


if __name__ == "__main__":
    unittest.main()
