"""CPU checks of the runs trained to equal displacement: the rate rule, the queue, the width binding and the reading."""
import contextlib
import io
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools.order_followup import ch_equal_report as er, ch_equal_rule as rule, ch_followup as fu, ch_forms as forms
from tools.order_followup import ch_grid, ch_transfer, test_ch_forms as tf

try:
    import torch
except ImportError:
    torch = None

PILOT = "k0-s2026122801-m0"
ORDERS = ((0, 2026122801), (2, 2026122802))
REFERENCE = {"adamw_ref": ("adamw", 1e-4), "muon_ref": ("muon", 1e-3)}
MATCHED = {"muon_at_adamw": ("muon", "adamw_ref"), "p1_at_adamw": ("p1", "adamw_ref"), "p05_at_adamw": ("p05", "adamw_ref"),
           "p025_at_adamw": ("p025", "adamw_ref"), "adamw_at_muon": ("adamw", "muon_ref")}
FIXED = {"adamw_lr2e-4": ("adamw", 2e-4), "adamw_lr3e-4": ("adamw", 3e-4)}
# Displacement of every hidden optimizer at a peak rate of 1e-4, and its exponent in the rate.
LAW = {"adamw": (24.5, .95), "muon": (7., .85), "p1": (7.6, .93), "p05": (8.8, .94), "p025": (9.3, .94)}


def law(arm, lr, rotation=0, mirror=0, table=LAW):
    if callable(table[arm]):
        return table[arm](lr)
    c, a = table[arm]
    return c * (lr / 1e-4) ** a * (1 + .004 * mirror + .002 * rotation)


def simulate(first, target, fn, pilot=None):
    """The search of one unit against a displacement function. Returns its history and the accepted run."""
    history, rate = [], rule.start_rate(first, pilot, target)
    for n in range(1, rule.MAX_RUNS + 1):
        history.append((rate, fn(rate)))
        if rule.within(history[-1][1], target):
            return history, n
        rate = rule.next_rate(history, target, first, pilot.get("exponent") if pilot else None)
        if any(math.isclose(rate, r, rel_tol=1e-9) for r, _ in history):
            break
    return history, None


class Rule(unittest.TestCase):
    def test_one_run_is_moved_along_a_power_law(self):
        self.assertAlmostEqual(rule.next_rate([(4e-4, 30.)], 24., 4e-4), 4e-4 * (24 / 30) ** (1 / rule.EXPONENT))
        self.assertAlmostEqual(rule.next_rate([(4e-4, 30.)], 24., 4e-4, hint=.8), 4e-4 * (24 / 30) ** (1 / .8))

    def test_two_runs_on_one_side_give_their_own_exponent(self):
        e = math.log(32 / 40) / math.log(3 / 4)
        self.assertAlmostEqual(rule.next_rate([(4e-4, 40.), (3e-4, 32.)], 24., 4e-4, hint=.6), 3e-4 * (24 / 32) ** (1 / e))
        # The run whose rate lies farthest toward the target is the one that is moved, whatever the order of the runs.
        self.assertAlmostEqual(rule.next_rate([(3e-4, 32.), (4e-4, 40.)], 24., 4e-4), 3e-4 * (24 / 32) ** (1 / e))
        # An exponent outside the registered range is not used.
        self.assertIsNone(rule.exponent((4e-4, 40.), (3.9e-4, 32.)))
        self.assertAlmostEqual(rule.next_rate([(4e-4, 40.), (3.9e-4, 32.)], 24., 4e-4), 3.9e-4 * (24 / 32) ** (1 / rule.EXPONENT))
        self.assertAlmostEqual(rule.next_rate([(4e-4, 40.), (3.9e-4, 32.)], 24., 4e-4, hint=.7), 3.9e-4 * (24 / 32) ** (1 / .7))
        self.assertIsNone(rule.exponent((4e-4, 40.), (4e-4, 32.)))
        self.assertIsNone(rule.exponent((4e-4, 40.), (3e-4, 40.)))

    def test_a_bracket_is_interpolated_in_the_logarithms(self):
        got = rule.next_rate([(4e-4, 30.), (2e-4, 15.), (3e-4, 22.)], 24., 4e-4)
        self.assertAlmostEqual(got, 3e-4 * (4 / 3) ** (math.log(24 / 22) / math.log(30 / 22)))

        def f(r):
            return 7. * (r / 1e-4) ** .85
        self.assertAlmostEqual(rule.next_rate([(3e-4, f(3e-4)), (5e-4, f(5e-4))], f(4.2e-4), 4e-4), 4.2e-4)
        # Displacements that fall as the rate rises are not interpolated.
        self.assertAlmostEqual(rule.next_rate([(3e-4, 26.), (4e-4, 23.)], 24., 4e-4), 4e-4 * (24 / 23) ** (1 / rule.EXPONENT))

    def test_rates_stay_in_the_registered_span(self):
        self.assertEqual(rule.next_rate([(4e-4, 400.)], 24., 4e-4), 4e-4 / rule.SPAN)
        self.assertEqual(rule.next_rate([(4e-4, 1.)], 24., 4e-4), 4e-4 * rule.SPAN)

    def test_other_units_start_from_the_accepted_run_of_the_pilot(self):
        self.assertEqual(rule.start_rate(4e-4, None, 24.), 4e-4)
        self.assertEqual(rule.start_rate(4e-4, dict(accepted=None, exponent=.8), 24.), 4e-4)
        pilot = dict(accepted=2, rate=4.4e-4, displacement=24.5, exponent=.85)
        self.assertAlmostEqual(rule.start_rate(4e-4, pilot, 24.), 4.4e-4 * (24 / 24.5) ** (1 / .85))
        self.assertAlmostEqual(rule.start_rate(4e-4, dict(pilot, exponent=None), 24.), 4.4e-4 * (24 / 24.5) ** (1 / rule.EXPONENT))

    def test_tolerance(self):
        self.assertTrue(rule.within(24.2, 24.) and rule.within(23.8, 24.) and rule.within(24., 24.))
        self.assertFalse(rule.within(24.3, 24.) or rule.within(23.7, 24.))
        self.assertTrue(rule.within(24.3, 24., .02) and not rule.within(24.6, 24., .02))
        self.assertEqual((rule.TOLERANCE, rule.MAX_RUNS), (.01, 5))

    def test_a_search_ends_within_five_runs_from_a_poor_first_rate(self):
        def curved(a, c):
            return lambda r: c * (r / 1e-4) ** (a + .05 * math.log(r / 1e-4))
        for first, fn, target in ((4.5e-4, curved(.85, 7.), 24.6), (6.6e-4, curved(.85, 5.5), 24.6), (1.6e-4, curved(.95, 24.5), 52.),
                                  (2.9e-4, curved(.95, 24.5), 66.), (3.3e-4, curved(.93, 9.), 24.6)):
            with self.subTest(first=first):
                history, accepted = simulate(first, target, fn)
                self.assertEqual(accepted, len(history))
                self.assertLessEqual(accepted, 4)
                self.assertEqual(rule.replay(first, None, target, history), (accepted, True))
                # A rate that the rule does not give, a run after the accepted one, and a search cut short.
                changed = [(r * (1.001 if i == 1 else 1.), d) for i, (r, d) in enumerate(history)]
                self.assertEqual(rule.replay(first, None, target, changed), (None, False))
                self.assertEqual(rule.replay(first, None, target, history + [history[-1]]), (None, False))
                self.assertEqual(rule.replay(first, None, target, history[:-1]), (None, True))
                self.assertEqual(rule.replay(first * 1.01, None, target, history), (None, False))
                # Another unit starts from this one and needs no more runs.
                pilot = dict(accepted=accepted, rate=history[-1][0], displacement=history[-1][1], exponent=rule.last_exponent(history))
                other, got = simulate(first, target * 1.02, lambda r: fn(r) * 1.015, pilot)
                self.assertTrue(got is not None and got <= accepted)
                self.assertEqual(rule.replay(first, pilot, target * 1.02, other), (got, True))
                self.assertEqual(rule.replay(first, None, target * 1.02, other), (None, False))

    def test_a_target_out_of_reach_ends_the_search(self):
        history, accepted = simulate(4e-4, 24., lambda r: 7.)
        self.assertEqual((accepted, len(history)), (None, 2))
        self.assertEqual(history[1][0], 4e-4 * rule.SPAN)
        self.assertEqual(rule.replay(4e-4, None, 24., history), (None, True))
        # A displacement that jumps over the target is never accepted, and the search stops at five runs.
        history, accepted = simulate(4e-4, 24., lambda r: 20. if r < 3.3e-4 else 28.)
        self.assertEqual((accepted, len(history)), (None, rule.MAX_RUNS))
        self.assertEqual(rule.replay(4e-4, None, 24., history), (None, True))
        self.assertEqual(rule.replay(4e-4, None, 24., history + [(3.3e-4, 24.)]), (None, False))
        # Runs below the target: the highest rate is moved up.
        self.assertAlmostEqual(rule.next_rate([(2e-4, 15.), (3e-4, 15.)], 24., 4e-4), 3e-4 * (24 / 15) ** (1 / rule.EXPONENT))


def tasks(first, orders=ORDERS, ladder=True):
    """The tasks of one width as ch_equal lists them, for the orders of one block."""
    out = {}
    for r, s in orders:
        for m in (0, 1):
            head = dict(rotation=r, seed=s, mirror=m)
            unit = f"k{r}-s{s}-m{m}"
            for cell, (arm, lr) in REFERENCE.items():
                out[f"{unit}-{cell}"] = dict(head, block="core", cell=cell, kind="reference", arm=arm, lr=lr)
            for cell, rate in first.items():
                arm, target = MATCHED[cell]
                out[f"{unit}-{cell}"] = dict(head, block="core", cell=cell, kind="matched", arm=arm, target=target, first=rate)
            if ladder:
                for cell, (arm, lr) in FIXED.items():
                    out[f"{unit}-{cell}"] = dict(head, block="ladder", cell=cell, kind="fixed", arm=arm, lr=lr)
    return out


@unittest.skipIf(torch is None, "needs pytorch")
class Tasks(unittest.TestCase):
    def test_cells_of_every_width(self):
        from tools.order_followup import ch_equal as eq, ch_rates as rt, ch_scales as sc
        self.assertEqual((eq.PILOT, eq.REFERENCE, eq.MATCHED, eq.FIXED), (PILOT, REFERENCE, MATCHED, FIXED))
        self.assertEqual({s: eq.MICRO[s] for s in sc.MICRO}, sc.MICRO)
        self.assertEqual((eq.MICRO["300m"], set(eq.MICRO)), (16, set(er.SIZES)))
        self.assertEqual((set(eq.MICRO) - {"300m"}, eq.NODES, eq.STEPS), (set(er.NEW), rt.NODES, rt.STEPS))
        self.assertEqual(set(er.CELLS), set(REFERENCE) | set(MATCHED) | set(FIXED))
        self.assertEqual(er.LADDER, ("adamw_ref", *FIXED))
        # The native cells and the fixed rates are cells of part F. Only its code keeps weights.
        self.assertTrue({*REFERENCE.values(), *FIXED.values()} <= set(rt.CELLS))
        self.assertTrue(all({**REFERENCE, **{c: v[:1] for c, v in MATCHED.items()}}[c][0] in ("adamw", "muon") for c in eq.KEPT))
        for size, total, due, cells in (("300m", 64, 56, 5), ("130m", 48, 28, 3), ("520m", 48, 28, 3), ("1.2b", 48, 28, 3)):
            todo = eq.tasks(size)
            self.assertEqual((len(todo), sum(e["block"] in eq.DEFAULT[size] for e in todo.values()), len(eq.FIRST[size])),
                             (total, due, cells))
            self.assertEqual({n: e for n, e in todo.items() if e["block"] != "extra"}, tasks(eq.FIRST[size]))
            extra = {n: dict(e, block="core") for n, e in todo.items() if e["block"] == "extra"}
            self.assertEqual(extra, tasks(eq.FIRST[size], ((0, 2026122803), (2, 2026122804)), ladder=False))
            for name, e in todo.items():
                self.assertEqual(name, f"{eq.unit(e)}-{e['cell']}")
                self.assertEqual(e["rotation"], 2 * ((e["seed"] - 2026122801) % 2))
                if e["kind"] == "matched":
                    self.assertEqual((e["arm"], e["target"]), MATCHED[e["cell"]])
                    self.assertTrue(1e-4 < e["first"] < 1e-3)
        self.assertEqual(set(eq.FIRST["300m"]), set(MATCHED))
        self.assertEqual(eq.DEFAULT, {"300m": ("core", "extra"), "130m": ("core", "ladder"), "520m": ("core", "ladder"),
                                      "1.2b": ("core", "ladder")})

    def test_order_of_the_queue(self):
        from tools.order_followup import ch_equal as eq
        plan = dict(tasks=eq.tasks("130m"), pilot=PILOT)
        got = eq.order(plan, ("core", "ladder"))
        units = [f"k{r}-s{s}-m{m}" for r, s in ORDERS for m in (0, 1)]
        cells = ("muon_at_adamw", "p1_at_adamw", "adamw_at_muon")
        self.assertEqual(got, [f"{u}-{c}" for u in units for c in REFERENCE] + [f"{PILOT}-{c}" for c in cells]
                         + [f"{u}-{c}" for u in units[1:] for c in cells] + [f"{u}-{c}" for u in units for c in FIXED])
        self.assertEqual(eq.order(plan, ("ladder",)), got[-8:])
        self.assertEqual(len(eq.order(plan, eq.BLOCKS)), 48)

    def test_the_binding_leads_to_the_base_of_the_plan_and_is_undone(self):
        from tools.order_followup import ch_equal as eq
        ch, seen = eq.ch, []

        def stage(name, arm):
            seen.append((name, arm))
            return Path("x"), {"repo": name}

        def step(*a, micro=16):
            seen.append(micro)
            return "v"
        block = dict(group="1.2b-adamw", base={"repo": "1.2b-adamw"}, microbatch=4)
        with patch.object(ch.sources, "stage", stage), patch.object(ch.mixed, "step_model", step):
            with eq.bound(block) as used:
                self.assertEqual(ch.mixed.GROUP, "1.2b-adamw")
                self.assertEqual(ch.sources.stage(ch.mixed.GROUP, "base"), (Path("x"), {"repo": "1.2b-adamw"}))
                self.assertEqual(ch.mixed.step_model(1, 2, 3, 4, 5, 6, 7, 8, micro=16), "v")
                for other in (("300m-adamw", "base"), ("1.2b-adamw", "all")):
                    with self.assertRaises(ValueError):
                        ch.sources.stage(*other)
            self.assertEqual((seen, used), ([("1.2b-adamw", "base"), 4], dict(staged=1, updates=1)))
            self.assertEqual(ch.mixed.GROUP, "300m-adamw")
            self.assertTrue(ch.sources.stage is stage and ch.mixed.step_model is step)
            with eq.bound(dict(block, base={"repo": "another"})):
                with self.assertRaises(ValueError):
                    ch.sources.stage("1.2b-adamw", "base")
            with self.assertRaises(KeyError):
                with eq.bound(block):
                    raise KeyError("x")
            self.assertEqual(ch.mixed.GROUP, "300m-adamw")
            self.assertTrue(ch.sources.stage is stage and ch.mixed.step_model is step)

    def test_scale_of_every_width(self):
        from tools.order_followup import ch_equal as eq
        groups = eq.ch.sources.GROUPS
        for size in eq.MICRO:
            b = groups[size + "-adamw"]
            base = dict(repo=b["repo"], revision=b["revision"], subfolder="", sha256=b["sha256"])
            got = eq.scale(size, dict(base=base))
            self.assertEqual((got["group"], got["base"], got["microbatch"], got["global_batch"], got["hidden_matrices"]),
                             (size + "-adamw", base, eq.MICRO[size], 64, 224))
        with self.assertRaises(ValueError):
            eq.scale("300m", dict(base=dict(repo="another")))
        self.assertEqual(len({groups[s + "-adamw"]["revision"] for s in eq.MICRO}), 4)


@unittest.skipIf(torch is None, "needs pytorch")
class Queue(unittest.TestCase):
    NODES = (155, 248, 341, 434, 527, 620, 682)

    def world(self, stack, size, table=LAW, fail=None):
        """A root in which the two frozen runners are replaced by a displacement law."""
        from tools.order_followup import ch_equal as eq
        ch = eq.ch
        c = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        block = dict(group=size + "-adamw", base={"repo": size + "-adamw"}, microbatch=eq.MICRO[size])
        plan = dict(size=size, scale=block, tasks=eq.tasks(size), pilot=PILOT, nodes=list(self.NODES), tolerance=rule.TOLERANCE,
                    max_runs=rule.MAX_RUNS, kept=list(eq.KEPT), default_blocks=list(eq.DEFAULT[size]))
        log = SimpleNamespace(calls=[], micro=[], sleeps=[], out=io.StringIO(), fail=fail or {})

        def train(q, t, root, training, given, key, path, device, meta, smoke, keep):
            e = meta["experiment"]
            folder, receipt = ch.sources.stage(ch.mixed.GROUP, "base")
            self.assertEqual((receipt, receipt, meta["key"], meta["plan"], path),
                             (training["base"], given["scale"]["base"], key, ch.D(given), root / "runs" / key))
            self.assertFalse(smoke)
            ch.mixed.step_model(*[None] * 8, micro=16)
            log.calls.append((key, e["arm"], e["lr"], keep))
            if key in log.fail:
                raise log.fail[key]
            d = law(e["arm"], e["lr"], e["rotation"], e["mirror"], table)
            if keep:
                (path / eq.rt.WEIGHTS).write_bytes(b"w")
            return {f"step_{n}": dict(step=n, displacement=dict(norm=d * n / 682, relative=.1)) for n in self.NODES}
        stack.enter_context(patch.dict(sys.modules, {"fcntl": SimpleNamespace(flock=lambda *a: None, LOCK_EX=2, LOCK_NB=4)}))
        for obj, name, fn in ((eq, "checked", lambda root, t, p: dict(base=p["scale"]["base"])), (ch.run, "setup", lambda: "cpu"),
                              (eq.rt, "train", lambda *a, smoke=False, keep=True: train(*a, smoke, keep)),
                              (eq.sp, "train", lambda *a, smoke=False: train(*a, smoke, None)),
                              (ch.sources, "stage", lambda group, arm: (c, {"repo": group})),
                              (ch.mixed, "step_model", lambda *a, micro=16: log.micro.append(micro)),
                              (torch.cuda, "get_device_name", lambda *a: "dummy"), (torch.cuda, "empty_cache", lambda: None),
                              (eq.time, "sleep", log.sleeps.append)):
            stack.enter_context(patch.object(obj, name, fn))
        stack.enter_context(contextlib.redirect_stdout(log.out))
        return eq, c, plan, log

    def check(self, eq, c, plan, blocks, log, unmatched=()):
        """Every task of the blocks has ended, every search follows the rule, and only accepted end points are kept."""
        load = eq.ch.run.load
        for name, e in plan["tasks"].items():
            if e["block"] not in blocks:
                self.assertFalse((c / "runs" / name).exists() or (c / "tasks" / name / "match.json").exists())
                continue
            if e["kind"] != "matched":
                self.assertTrue((c / "runs" / name / "done.json").exists())
                self.assertEqual((c / "runs" / name / eq.rt.WEIGHTS).exists(), e["cell"] in eq.KEPT)
                continue
            m = load(c / "tasks" / name / "match.json")
            target = load(c / "runs" / m["reference"] / "done.json")["result"]["step_682"]["displacement"]["norm"]
            pilot = None if m["unit"] == PILOT else load(c / "tasks" / f"{PILOT}-{e['cell']}" / "match.json")
            pairs = [(h["rate"], h["displacement"]) for h in m["history"]]
            self.assertEqual((m["target"], m["reference"]), (target, f"{m['unit']}-{e['target']}"))
            self.assertEqual(rule.replay(e["first"], pilot, target, pairs), (m["accepted"], True))
            self.assertEqual(m["accepted"] is None, name in unmatched)
            for h in m["history"]:
                run = c / "runs" / f"{name}-i{h['iteration']}"
                done = load(run / "done.json")
                self.assertEqual(done["meta"]["experiment"], dict(rotation=e["rotation"], seed=e["seed"], mirror=e["mirror"],
                                                                  block=e["block"], cell=e["cell"], arm=e["arm"], lr=h["rate"],
                                                                  iteration=h["iteration"]))
                self.assertEqual(done["bound"], dict(staged=1, updates=1))
                self.assertEqual((run / eq.rt.WEIGHTS).exists(), h["iteration"] == m["accepted"] and e["cell"] in eq.KEPT)
            if m["accepted"] is not None:
                self.assertLessEqual(abs(m["ratio"] - 1), rule.TOLERANCE)
                self.assertEqual((m["key"], m["ratio"]), (f"{name}-i{m['accepted']}", m["displacement"] / target))
        self.assertEqual(eq.ch.mixed.GROUP, "300m-adamw")

    def test_every_search_ends_at_the_displacement_of_its_reference(self):
        for size in ("520m", "300m"):
            with self.subTest(size=size), contextlib.ExitStack() as stack:
                eq, c, plan, log = self.world(stack, size)
                blocks = eq.DEFAULT[size]
                eq.worker(c, c, [(c, plan, blocks)], True)
                self.check(eq, c, plan, blocks, log)
                self.assertEqual(set(log.micro), {eq.MICRO[size]})
                keys = [k for k, *_ in log.calls]
                # The native cells of the core first, then the searches of the pilot unit, each to its end.
                self.assertEqual(keys[:8], [f"k{r}-s{s}-m{m}-{cell}" for r, s in ORDERS for m in (0, 1) for cell in REFERENCE])
                searches = [k.rsplit("-i", 1)[0] for k in keys[8:]]
                first = list(dict.fromkeys(searches))[:len(eq.FIRST[size])]
                self.assertEqual(first, [f"{PILOT}-{cell}" for cell in eq.FIRST[size]])
                self.assertEqual(len(keys), len(set(keys)))
                # The runs of the family arms carry no weights, and no rate of the two native cells was searched.
                self.assertTrue(all(keep is None for k, arm, lr, keep in log.calls if arm.startswith("p")))
                self.assertEqual({lr for k, arm, lr, keep in log.calls if k.endswith("_ref")}, {1e-4, 1e-3})
                runs = len(keys)
                self.assertLess(runs, 2.2 * sum(e["block"] in blocks for e in plan["tasks"].values()))
                # Nothing is run twice.
                eq.worker(c, c, [(c, plan, blocks)], True)
                self.assertEqual((len(log.calls), log.sleeps), (runs, []))
                self.assertIn("No remaining unlocked tasks", log.out.getvalue())
                eq.status(c, plan)

    def test_without_weights(self):
        with contextlib.ExitStack() as stack:
            eq, c, plan, log = self.world(stack, "130m")
            eq.worker(c, c, [(c, plan, ("core",))], False)
            self.assertFalse(list(c.glob("runs/*/" + eq.rt.WEIGHTS)))
            self.assertTrue(all(not keep for *_, keep in log.calls))
            self.assertEqual(len(list(c.glob("tasks/*/match.json"))), 12)

    def test_a_block_whose_pilot_has_not_run_waits_and_then_stops(self):
        with contextlib.ExitStack() as stack:
            eq, c, plan, log = self.world(stack, "300m")
            eq.worker(c, c, [(c, plan, ("extra",))], True)
            self.assertEqual([k for k, *_ in log.calls],
                             [f"k{r}-s{s}-m{m}-{cell}" for r, s in ((0, 2026122803), (2, 2026122804)) for m in (0, 1)
                              for cell in REFERENCE])
            self.assertEqual(log.sleeps, [eq.POLL_SECONDS] * 2)
            self.assertIn("STOPPED", log.out.getvalue())
            self.assertFalse(list(c.glob("tasks/*/match.json")))
            eq.worker(c, c, [(c, plan, ("core",))], True)
            eq.worker(c, c, [(c, plan, ("extra",))], True)
            self.check(eq, c, plan, ("core", "extra"), log)

    def test_a_worker_goes_on_to_the_next_width_instead_of_waiting(self):
        with contextlib.ExitStack() as stack:
            eq, c, plan, log = self.world(stack, "300m")
            other = dict(plan, size="130m", tasks=eq.tasks("130m"), default_blocks=list(eq.DEFAULT["130m"]),
                         scale=dict(group="130m-adamw", base={"repo": "130m-adamw"}, microbatch=eq.MICRO["130m"]))
            d = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            # Nothing but the extension at the first width, whose searches wait for a pilot unit that never runs.
            with patch.object(eq, "run_one", wraps=eq.run_one) as runs:
                eq.worker(c, c, [(c, plan, ("extra",)), (d, other, ("core", "ladder"))], True)
            roots = [call.args[2] for call in runs.call_args_list]
            self.assertEqual(roots[:8], [c] * 8)
            self.assertEqual(set(roots[8:]), {d})
            self.assertEqual(len(list(d.glob("tasks/*/match.json"))), 12)
            self.assertEqual(len(list(d.glob("runs/*_lr*/done.json"))), 8)
            self.assertFalse(list(c.glob("tasks/*/match.json")))
            self.assertEqual(log.sleeps, [eq.POLL_SECONDS] * 2)
            self.assertIn("STOPPED", log.out.getvalue())
            self.assertIn("300m:k0-s2026122803-m0-muon_at_adamw", log.out.getvalue())

    def test_failed_trainings_and_targets_out_of_reach(self):
        bad = ValueError("Invalid loss or missing gradient")
        fail = {"k0-s2026122801-m1-adamw_at_muon-i1": bad, "k2-s2026122802-m0-adamw_ref": bad, "k2-s2026122802-m1-adamw_lr3e-4": bad}
        table = dict(LAW, p1=lambda r: 9.)
        lost = {f"k{r}-s{s}-m{m}-p1_at_adamw" for r, s in ORDERS for m in (0, 1)} | {
            "k0-s2026122801-m1-adamw_at_muon", "k2-s2026122802-m0-muon_at_adamw"}
        with contextlib.ExitStack() as stack:
            eq, c, plan, log = self.world(stack, "130m", table, fail)
            blocks = eq.DEFAULT["130m"]
            eq.worker(c, c, [(c, plan, blocks)], True)
            load = eq.ch.run.load
            for key in fail:
                self.assertTrue((c / "runs" / key / "diverged.json").exists() and not (c / "runs" / key / "done.json").exists())
            reasons = {n: load(c / "tasks" / n / "match.json")["reason"] for n in lost}
            self.assertEqual(reasons["k0-s2026122801-m1-adamw_at_muon"], "the training of run 1 failed")
            self.assertEqual(reasons["k2-s2026122802-m0-muon_at_adamw"], "the training of the reference failed")
            self.assertEqual(reasons["k2-s2026122802-m0-p1_at_adamw"], "the training of the reference failed")
            self.assertEqual(reasons[f"{PILOT}-p1_at_adamw"], "the rule gives a rate that was already run")
            self.assertEqual(len(load(c / "tasks" / f"{PILOT}-p1_at_adamw" / "match.json")["history"]), 2)
            # The other searches go on, and a unit whose pilot has no accepted run starts from the registered rate.
            m = load(c / "tasks" / "k0-s2026122801-m1-p1_at_adamw" / "match.json")
            self.assertEqual(m["history"][0]["rate"], eq.FIRST["130m"]["p1_at_adamw"])
            ok = [n for n, e in plan["tasks"].items() if e["kind"] == "matched" and e["block"] in blocks and n not in lost]
            self.assertEqual(len(ok), 12 - len(lost))
            self.assertTrue(all(load(c / "tasks" / n / "match.json")["accepted"] for n in ok))
            runs = len(log.calls)
            eq.worker(c, c, [(c, plan, blocks)], True)
            self.assertEqual(len(log.calls), runs)
            # A fault of the machine stops the worker and leaves the task to be taken again.
            name = "k2-s2026122802-m1-muon_at_adamw"
            first = load(c / "tasks" / name / "match.json")
            (c / "tasks" / name / "match.json").unlink()
            (c / "runs" / (name + "-i1") / "done.json").unlink()
            log.fail[name + "-i1"] = RuntimeError("CUDA out of memory.")
            with self.assertRaises(RuntimeError):
                eq.worker(c, c, [(c, plan, blocks)], True)
            self.assertFalse((c / "runs" / (name + "-i1") / "diverged.json").exists() or (c / "tasks" / name / "match.json").exists())
            del log.fail[name + "-i1"]
            eq.worker(c, c, [(c, plan, blocks)], True)
            self.assertEqual(load(c / "tasks" / name / "match.json"), first)

    def test_a_finished_run_of_another_rate_is_refused(self):
        with contextlib.ExitStack() as stack:
            eq, c, plan, log = self.world(stack, "130m")
            eq.worker(c, c, [(c, plan, ("core",))], True)
            name = f"{PILOT}-muon_at_adamw"
            (c / "tasks" / name / "match.json").unlink()
            done = eq.ch.run.load(c / "runs" / (name + "-i1") / "done.json")
            done["meta"]["experiment"]["lr"] *= 1.01
            eq.ch.run.save(c / "runs" / (name + "-i1") / "done.json", done)
            with self.assertRaises(ValueError):
                eq.worker(c, c, [(c, plan, ("core",))], True)


@unittest.skipIf(torch is None, "needs pytorch")
class Frozen(unittest.TestCase):
    """The frozen runners of parts F and C on a toy model, through the binding of another width."""
    SHORT = dict(STEPS=66, WARMUP=5, NODES=(15, 24, 33, 42, 51, 60, 66))

    def test_searches_with_the_frozen_code(self):
        from tools.order_followup import ch_equal as eq
        from tools.e4f_code.vartrace.reuse.optim import MuonLM
        ch, rt, sp = eq.ch, eq.rt, eq.sp
        with patch.object(sys, "path", [str(ch.probes.VT), *sys.path]):
            import train_surface as tr
        size, steps = "520m", self.SHORT["STEPS"]
        examples = {i: dict(family_id=f"f{i % 16}", input_ids=[1, i + 2], labels=[1, i + 2]) for i in range(682)}
        encoded = {i: {k: row[k] for k in ("input_ids", "labels")} for i, row in examples.items()}
        ids = [i for i in range(682) for _ in range(64)]
        tok = SimpleNamespace(pad_token_id=0)
        panel = dict(rows=[{}] * 2048, transfer=[{}] * 512, monitor=[{}] * 256, sha256="toy")
        block = dict(group=size + "-adamw", base={"repo": size}, microbatch=eq.MICRO[size])
        todo = eq.tasks(size)
        for e in todo.values():
            if e["kind"] == "matched":
                e["first"] = {"muon_at_adamw": 2.5e-4, "p1_at_adamw": 2.5e-4, "adamw_at_muon": 5e-4}[e["cell"]]
        plan = dict(size=size, scale=block, tasks=todo, pilot=PILOT, nodes=list(self.SHORT["NODES"]), tolerance=rule.TOLERANCE,
                    max_runs=rule.MAX_RUNS, kept=list(eq.KEPT), panels={})
        made = []

        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.hidden = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(2, 3) * .02) for _ in range(224)])
                self.bias = torch.nn.Parameter(torch.randn(2))

        def load(*a, **kw):
            torch.manual_seed(1)
            return Toy()

        def make(model, config):
            def adam(ps, rate):
                return torch.optim.AdamW(ps, lr=rate, betas=(.9, .95), weight_decay=0., foreach=False)
            made.append((config.optimizer, config.main_lr))
            hidden = list(model.hidden)
            main = adam(hidden, config.main_lr) if config.optimizer == "adamw" else MuonLM(hidden, lr=config.main_lr)
            return main, adam([model.bias], config.aux_lr), dict(hidden_matrix_count=224, unique_coverage_pass=True)

        def step(net, trainer, opts, sched, enc, batch, *args, micro):
            n = sched[0].last_epoch
            # The update of every run is taken at the microbatch of this width.
            self.assertEqual((batch, micro, len(opts)), ([n] * 64, eq.MICRO[size], 2))
            rates = [o.param_groups[0]["lr"] for o in opts]
            for p in net.parameters():
                p.grad = p.detach().clone().add_(.1)
            for o in opts:
                o.step()
            for s in sched:
                s.step()
            return dict(train_loss=.1, grad_norm=1., target_tokens=1, lr=rates[0], aux_lr=rates[1])

        def grid(model, *a, **kw):
            return dict(sha256="toy", rows=panel["rows"], by_family={}, pooled={"C": float(model.bias.sum())})
        with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
            c = Path(temp)
            for m in (0, 1):
                ch.run.save(c / f"mixed/mixed/runs/k0-o22-m{m}-adamw/trained.json",
                            dict(target_tokens=steps, encoding_sha256=ch.D(encoded)))
            for mod in (rt, sp):
                stack.enter_context(patch.object(mod, "SAVE_SECONDS", 10 ** 9))
                for name, value in self.SHORT.items():
                    stack.enter_context(patch.object(mod, name, value))
                stack.enter_context(patch.object(mod, "LABELS", tuple(f"step_{n}" for n in self.SHORT["NODES"])))
            for obj, name, fn in ((ch, "curriculum", lambda *a: (examples, ids)), (ch, "get_panel", lambda *a, **kw: panel),
                                  (ch, "inference", torch.inference_mode), (ch.sources, "stage", lambda group, arm: (c, {"repo": size})),
                                  (tr, "_load_tokenizer", lambda *a: tok), (tr, "encode_example", lambda r, *a, **kw: r),
                                  (tr, "_load_model", load), (tr, "_optimizers", make), (ch.run, "load_model", lambda *a: (Toy(), tok)),
                                  (ch.mixed, "step_model", step), (ch, "readout", lambda path, label, model, *a, **kw: grid(model)),
                                  (ch.ch_grid, "evaluate", grid), (ch.ch_transfer, "monitor", lambda *a, **kw: .01),
                                  (ch.ch_transfer, "evaluate", lambda *a, **kw: dict(macro={}, predictions=[{}] * 512)),
                                  (torch.cuda, "get_rng_state", lambda *a: torch.get_rng_state()),
                                  (torch.cuda, "set_rng_state", lambda *a, **kw: None)):
                stack.enter_context(patch.object(obj, name, fn))
            for backend in (torch.backends.cuda.matmul, torch.backends.cudnn):
                stack.callback(setattr, backend, "allow_tf32", backend.allow_tf32)
            stack.enter_context(torch.random.fork_rng(devices=[]))
            stack.enter_context(patch.object(sys, "path", list(sys.path)))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            training, stamp, last = dict(base=block["base"]), dict(gpu="dummy"), f"step_{steps}"

            def go(name):
                return eq.advance(c, c, c, plan, training, name, "cpu", stamp, True)
            # A search waits for its reference, and a unit other than the pilot waits for the pilot.
            self.assertEqual(go(f"{PILOT}-muon_at_adamw"), "waiting")
            self.assertEqual(go(f"{PILOT}-adamw_ref"), "ran")
            self.assertEqual(go(f"{PILOT}-adamw_ref"), "finished")
            self.assertEqual(go("k0-s2026122801-m1-adamw_ref"), "ran")
            self.assertEqual(go("k0-s2026122801-m1-muon_at_adamw"), "waiting")
            done = ch.run.load(c / "runs" / f"{PILOT}-adamw_ref" / "done.json")
            self.assertEqual(done["bound"], dict(staged=1, updates=steps))
            target = done["result"][last]["displacement"]["norm"]
            for cell, arm in (("muon_at_adamw", "muon"), ("p1_at_adamw", "p1")):
                name = f"{PILOT}-{cell}"
                self.assertEqual(go(name), "ran")
                self.assertEqual(go(name), "finished")
                m = ch.run.load(c / "tasks" / name / "match.json")
                self.assertTrue(m["accepted"] and len(m["history"]) <= rule.MAX_RUNS)
                self.assertEqual(rule.replay(2.5e-4, None, target, [(h["rate"], h["displacement"]) for h in m["history"]]),
                                 (m["accepted"], True))
                # The displacement on record is that of the readout of the last step of the accepted run.
                packet = ch.run.load(c / "runs" / m["key"] / (last + ".json.gz"))
                self.assertEqual(packet["displacement"]["norm"], m["displacement"])
                self.assertLessEqual(abs(m["displacement"] / target - 1), rule.TOLERANCE)
                self.assertEqual({r["arm"] for r in packet["metrics"]}, {arm})
                self.assertEqual(packet["metrics"][0]["lr"], m["rate"] * rt.factor(0))
                self.assertEqual(len(list((c / "runs" / m["key"]).glob("step_*.json.gz"))), 7)
                for h in m["history"]:
                    self.assertEqual((c / "runs" / f"{name}-i{h['iteration']}" / rt.WEIGHTS).exists(),
                                     arm == "muon" and h["iteration"] == m["accepted"])
            # The other mirror starts from the accepted run of the pilot unit.
            name = "k0-s2026122801-m1-muon_at_adamw"
            self.assertEqual(go(name), "ran")
            m, pilot = (ch.run.load(c / "tasks" / n / "match.json") for n in (name, f"{PILOT}-muon_at_adamw"))
            self.assertEqual(m["history"][0]["rate"], rule.start_rate(2.5e-4, pilot, m["target"]))
            self.assertTrue(m["accepted"] and len(m["history"]) <= len(pilot["history"]))
            self.assertEqual({o for o, _ in made}, {"adamw", "muon"})
            self.assertEqual(eq.ch.mixed.GROUP, "300m-adamw")


K = len(er.ALL)
R, S, CLASS = er.ALL.index("Rebind"), er.ALL.index("Seen"), er.ALL.index(forms.PRIMARY)
MOVED = dict(adamw_ref=24., muon_ref=52., muon_at_adamw=24.1, p1_at_adamw=23.9, p05_at_adamw=24.05, p025_at_adamw=23.95,
             adamw_at_muon=51.8, **{"adamw_lr2e-4": 48., "adamw_lr3e-4": 72.})


def levels(near=-4., far=-1., away=-6., flat=1.):
    """Rebind of every cell. AdamW loses ``away`` on its way to Muon's displacement, and Muon lies ``near`` and ``far`` from
    AdamW at the two displacements. The unflattened update lies ``flat`` above Muon."""
    slope = away / math.log(MOVED["muon_ref"] / MOVED["adamw_ref"])
    out = dict(adamw_ref=30., adamw_at_muon=30. + away, muon_at_adamw=30. + near, muon_ref=30. + away + far,
               p1_at_adamw=30. + near + flat, p05_at_adamw=30. + near + flat / 2, p025_at_adamw=30. + near + flat / 4)
    out.update({c: 30. + slope * math.log(MOVED[c] / MOVED["adamw_ref"]) for c in FIXED})
    return out


class Reading(unittest.TestCase):
    def records(self, skip=(), seen=None, noise=None, orders=ORDERS, cells=er.CELLS, **kw):
        level, out, families = levels(**kw), {}, np.linspace(-2., 2., 16)
        for r, s in orders:
            for m in (0, 1):
                for cell in cells:
                    if (cell, s, m) in skip:
                        continue
                    table = np.full((16, K), 50.)
                    extra = (noise or {}).get(cell, 0.) * np.where(np.arange(16) % 2, 1., -1.)
                    table[:, R] = level[cell] + families + .3 * m + .1 * r + extra
                    table[:, CLASS] = 100. - table[:, R]
                    table[:, S] = (seen or {}).get(cell, 95.)
                    d = MOVED[cell] * (1 + .01 * m)
                    out[f"k{r}-s{s}-m{m}-{cell}"] = dict(task=dict(cell=cell, rotation=r, seed=s, mirror=m), lr=1e-4, ratio=None,
                                                         nodes={682: (table, .01, d)})
        return out

    def diffs(self, **kw):
        return er.analyze(self.records(**kw), 682)

    def test_contrasts_are_differences_of_trained_cells(self):
        orders, cells, diffs, moved = self.diffs()
        got = er.words(diffs)["contrasts"]
        for name, value in ((er.NEAR, -4.), (er.FAR, -1.), (er.AWAY, -6.), (er.AWAY_MUON, -3.), (er.NATIVE, -7.), (er.NEAR_P1, -3.),
                            (er.SHAPE, 1.), ("near: p05* - muon*", .5), ("near: p025* - adamw", -3.75),
                            (er.SLOPE, -6. / math.log(52. / 24.)),
                            ("ladder: adamw@3e-4 - adamw", -6. * math.log(3.) / math.log(52. / 24.))):
            self.assertAlmostEqual(got[name]["mean"], value, msg=name)
            self.assertEqual((got[name]["orders"], got[name]["resampled"]), ([s for _, s in ORDERS], "families, one order per rotation"))
        self.assertEqual(set(diffs), set(er.CONTRASTS) | {er.SLOPE})
        self.assertAlmostEqual(moved["muon_ref"], 52. * 1.005)
        self.assertEqual(orders, list(ORDERS))
        # The native difference is the sum of the two parts along either path.
        p = er.pieces(cells)
        for path in ("through_adamw", "through_muon"):
            self.assertAlmostEqual(p[path]["distance"] + p[path]["at_equal_displacement"], p["native"])
        self.assertEqual((round(p["native"], 9), round(p["through_adamw"]["distance"], 9), round(p["through_muon"]["distance"], 9)),
                         (-7., -6., -3.))
        self.assertEqual(er.low_fit(cells), [])
        # The class of part E rises where Rebind falls and is read with the signs reversed.
        self.assertAlmostEqual(er.words(diffs, forms.PRIMARY, +1)["contrasts"][er.NEAR]["mean"], 4.)

    def test_words(self):
        for kw, reading, gap, distance in (
                (dict(near=-4., far=-1., away=-6.), "distance and family", er.GAPS[0], er.DISTANCES[0]),
                (dict(near=-8., far=1., away=-6.), "distance and family", er.GAPS[1], er.DISTANCES[1]),
                (dict(near=1., far=-4., away=-6.), "distance", er.GAPS[2], er.DISTANCES[0]),
                (dict(near=1., far=1., away=-6.), "distance", er.GAPS[3], er.DISTANCES[0]),
                (dict(near=-4., far=-4., away=1.), "family", er.GAPS[0], er.DISTANCES[3]),
                (dict(near=-4., far=-6., away=1.), "family", er.GAPS[0], er.DISTANCES[2]),
                (dict(near=1., far=1., away=1.), "neither shown", er.GAPS[3], er.DISTANCES[3])):
            with self.subTest(**kw):
                diffs = self.diffs(**kw)[2]
                for measure, sign in er.MEASURES[::2]:
                    got = er.words(diffs, measure, sign)
                    self.assertEqual((got["reading"], got["gap"], got["distance"]), (reading, gap, distance))
                    self.assertEqual(got["muon_better_at"], [n for n, v in ((er.NEAR, kw["near"]), (er.FAR, kw["far"])) if v > 0])
        for flat, word in ((1., er.FLAT[0]), (-1., er.FLAT[1])):
            self.assertEqual(er.words(self.diffs(flat=flat)[2])["flattening"], word)
        # A difference that changes sign from one family to the next is not shown.
        noisy = self.diffs(near=-.5, flat=.3, noise=dict(muon_at_adamw=6.))[2]
        got = er.words(noisy)
        self.assertEqual((got["reading"], got["gap"], got["flattening"]), ("distance", er.GAPS[2], er.FLAT[2]))
        self.assertEqual(er.predictions(noisy)["J1"]["verdict"], fu.VERDICTS[1])

    def test_predictions(self):
        got = er.predictions(self.diffs()[2])
        self.assertEqual([(n, r["contrast"], r["predicted"], r["verdict"]) for n, r in got.items()],
                         [(n, c, "negative", fu.VERDICTS[0]) for n, c, _ in er.PREDICTED])
        self.assertAlmostEqual(got["J1"]["mean"], -4.)
        self.assertEqual({r["verdict"] for r in er.predictions(self.diffs()[2], forms.PRIMARY, +1).values()}, {fu.VERDICTS[0]})
        self.assertEqual({r["predicted"] for r in er.predictions(self.diffs()[2], forms.PRIMARY, +1).values()}, {"positive"})
        against = er.predictions(self.diffs(near=4., far=4., away=6.)[2])
        self.assertEqual({r["verdict"] for r in against.values()}, {fu.VERDICTS[3]})
        self.assertEqual(er.PRIMARY, ("J1", "J2"))
        self.assertEqual([c for _, c, _ in er.PREDICTED[:2]], [er.NEAR, er.AWAY])

    def test_a_unit_without_an_accepted_run_drops_its_order_from_that_cell_only(self):
        orders, cells, diffs, moved = self.diffs(skip={("muon_at_adamw", 2026122801, 1)}, seen=dict(p1_at_adamw=70.))
        got = er.words(diffs)["contrasts"]
        self.assertEqual((got[er.NEAR]["orders"], got[er.NEAR]["resampled"]), ([2026122802], "families only"))
        self.assertEqual(got[er.AWAY_MUON]["orders"], [2026122802])
        self.assertEqual(got[er.SHAPE]["orders"], [2026122802])
        self.assertEqual(got[er.NEAR_P1]["orders"], [2026122801, 2026122802])
        self.assertEqual(got[er.FAR]["orders"], [2026122801, 2026122802])
        self.assertAlmostEqual(got[er.NEAR]["mean"], -4.)
        self.assertEqual(er.pieces(cells)["orders"], [2026122802])
        self.assertEqual(er.low_fit(cells), ["p1_at_adamw"])
        # With no run of a cell, its contrasts are not readable and the others stay.
        none = {("muon_at_adamw", s, m) for _, s in ORDERS for m in (0, 1)}
        orders, cells, diffs, moved = self.diffs(skip=none)
        got = er.words(diffs)
        self.assertEqual((got["reading"], got["gap"], got["distance"], got["flattening"]), (er.UNREAD,) * 4)
        self.assertEqual(er.predictions(diffs)["J1"]["verdict"], er.UNREAD)
        self.assertEqual(er.predictions(diffs)["J2"]["verdict"], fu.VERDICTS[0])
        self.assertIsNone(er.pieces(cells))

    def test_a_width_without_the_family_cells_and_four_orders(self):
        four = (*ORDERS[:1], (0, 2026122803), *ORDERS[1:], (2, 2026122804))
        orders, cells, diffs, moved = self.diffs(orders=four, cells=[c for c in er.CELLS if c not in FIXED])
        got = er.words(diffs)["contrasts"]
        self.assertNotIn(er.SLOPE, diffs)
        self.assertEqual((got[er.NEAR]["orders"], got[er.NEAR]["resampled"]),
                         ([2026122801, 2026122803, 2026122802, 2026122804], "families and orders"))
        self.assertEqual(er.predictions(diffs)["J5"]["verdict"], er.UNREAD)
        orders, cells, diffs, moved = self.diffs(cells=[c for c in er.CELLS if c not in ("p05_at_adamw", "p025_at_adamw")])
        self.assertEqual(set(diffs), {n for n in er.CONTRASTS if "p05" not in n and "p025" not in n} | {er.SLOPE})

    def test_widths_read_together(self):
        per = {s: self.diffs(near=near, far=far)[2] for s, near, far in (("130m", -6., -2.), ("520m", -4., -1.), ("1.2b", -2., 3.))}
        mean = er.pool(list(per.values()))
        block = er.summary(mean)["Rebind"]
        self.assertAlmostEqual(block["contrasts"][er.NEAR]["mean"], -4.)
        self.assertAlmostEqual(block["contrasts"][er.FAR]["mean"], 0.)
        self.assertEqual(set(mean), set(er.CONTRASTS) | {er.SLOPE})

        def rule_of(**widths):
            each = {s: er.predictions(self.diffs(**kw)[2]) for s, kw in widths.items()}
            pooled = er.predictions(er.pool([self.diffs(**kw)[2] for kw in widths.values()]))
            return er.overall(pooled, each)
        self.assertEqual(rule_of(a=dict(near=-6.), b=dict(near=-4.), c=dict(near=-2.)), "replicated")
        # One width against a primary prediction keeps the rule from "replicated", whatever the mean says.
        self.assertEqual(rule_of(a=dict(near=-6.), b=dict(near=-4.), c=dict(near=1.)), "partial")
        self.assertEqual(rule_of(a=dict(near=-6., away=2.), b=dict(near=-4., away=2.), c=dict(near=-2., away=2.)), "not replicated")
        noise = dict(muon_at_adamw=6.)
        self.assertEqual(rule_of(a=dict(near=-.5, noise=noise), b=dict(near=-.5, noise=noise), c=dict(near=-.5, noise=noise)), "partial")
        self.assertEqual(rule_of(a=dict(near=.5, noise=noise), b=dict(near=.5, noise=noise), c=dict(near=.5, noise=noise)),
                         "not replicated")
        # Orders that a width lacks leave the pool, and a contrast that a width lacks is not pooled.
        short = self.diffs(skip={("muon_at_adamw", 2026122801, 1)})[2]
        mean = er.pool([per["130m"], short])
        self.assertEqual(mean[er.NEAR][1], [(2, 2026122802)])
        self.assertEqual(mean[er.FAR][1], list(ORDERS))
        gone = self.diffs(skip={("muon_at_adamw", s, m) for _, s in ORDERS for m in (0, 1)})[2]
        self.assertNotIn(er.NEAR, er.pool([per["130m"], gone]))
        self.assertEqual(er.overall(er.predictions(er.pool([per["130m"], gone])), {}), er.UNREAD)


class Root:
    """A root of one width with packets in the format of the runs, written from a displacement law."""
    NODES, FACTOR, AUX = (1, 2), (1., .5), 3e-5
    cache = {}

    def __init__(self, folder, size="520m", first=None, table=LAW, counts=None, ladder=True, orders=ORDERS):
        self.path = Path(folder)
        first = first or dict(muon_at_adamw=5.3e-4, p1_at_adamw=4.8e-4, adamw_at_muon=2e-4)
        self.plan = dict(experiment=er.VERSION, size=size, scale=dict(group=size + "-adamw", microbatch=8),
                         tasks=tasks(first, orders, ladder), pilot=PILOT, nodes=list(self.NODES), factor=list(self.FACTOR),
                         aux_lr=self.AUX, tolerance=rule.TOLERANCE, max_runs=rule.MAX_RUNS, default_blocks=["core", "ladder"])
        self.table, self.digest = table, fu.digest(self.plan)
        # Valid Rebind outputs of each cell, in sixteenths of a family.
        self.counts = counts or dict(adamw_ref=5, muon_ref=2, muon_at_adamw=3, p1_at_adamw=4, adamw_at_muon=3,
                                     **{"adamw_lr2e-4": 4, "adamw_lr3e-4": 2})
        fu.save_json(self.path / "plan.json", self.plan)

    @classmethod
    def transfer(cls, count):
        """512 paired rows. ``count`` Rebind outputs of every family are valid, one more in the first eight families."""
        if count not in cls.cache:
            rows = []
            for f in range(16):
                for p in range(16):
                    common = dict(family_id=f"vt{f:02d}", parent_id=f"vt{f:02d}/{p}")
                    text = tf.TARGET if p < count + (f < 8) else tf.CASES["as_given"][0]
                    rows.append(dict(tf.record(tf.TARGET, **common), id=f"{f}/{p}/seen", arm="seen"))
                    rows.append(dict(tf.record(text, **common), id=f"{f}/{p}/rebind", arm="rebind"))
            cls.cache[count] = dict(predictions=rows, macro=ch_transfer.summarize(rows))
        return cls.cache[count]

    @classmethod
    def grid(cls, mirror):
        if ("grid", mirror) not in cls.cache:
            rows = [dict(id=f"{f}/{p}/{kind}/{bg}/{c}", h=2 * mirror - 1, family_id=f"vt{f:02d}", parent_id=f"vt{f:02d}/{p}", kind=kind,
                         background=bg, c=c, metrics=dict(C=float(f), H=1., aligned=f + 1., conflict=f - 1., unready_top=0.))
                    for f in range(16) for p in range(16) for kind in ch_grid.KINDS for bg in (0, 1) for c in (-1, 1)]
            cls.cache["grid", mirror] = dict(rows=rows, **ch_grid.summarize(rows))
        return cls.cache["grid", mirror]

    def run(self, key, exp, moved, packets=True):
        identity = fu.digest([self.digest, key, False])
        log = [dict(step=i + 1, arm=exp["arm"], lr=exp["lr"] * f, aux_lr=self.AUX * f) for i, f in enumerate(self.FACTOR)]
        result = {}
        for node in self.NODES:
            label, d = f"step_{node}", moved * node / self.NODES[-1]
            result[label] = dict(step=node, monitor=.01, displacement=dict(norm=d, relative=.1))
            if packets:
                fu.save_json(self.path / "runs" / key / (label + ".json.gz"),
                             dict(identity=identity, label=label, receipt=fu.digest([identity, label, log[:node]]), step=node,
                                  metrics=log[:node], monitor=.01, displacement=dict(norm=d, relative=.1),
                                  grid=self.grid(exp["mirror"]), transfer=self.transfer(self.counts[exp["cell"]])))
        fu.save_json(self.path / "runs" / key / "done.json", dict(meta=dict(plan=self.digest, key=key, experiment=exp), result=result))

    def fill(self, skip=()):
        """Every native and fixed run, then every search as the rule runs it against the law."""
        todo, matches = self.plan["tasks"], {}
        head = ("rotation", "seed", "mirror", "block", "cell", "arm")
        for name, e in todo.items():
            if e["kind"] != "matched" and name not in skip:
                self.run(name, {k: e[k] for k in (*head, "lr")}, law(e["arm"], e["lr"], e["rotation"], e["mirror"], self.table))
        for name in sorted(todo, key=lambda n: (n.rsplit("-", 1)[0] != PILOT, n)):
            e = todo[name]
            if e["kind"] != "matched" or name in skip:
                continue
            unit = f"k{e['rotation']}-s{e['seed']}-m{e['mirror']}"
            target = law(*REFERENCE[e["target"]], e["rotation"], e["mirror"], self.table)
            pilot = None if unit == PILOT else matches[f"{PILOT}-{e['cell']}"]
            history, accepted = simulate(e["first"], target, lambda r: law(e["arm"], r, e["rotation"], e["mirror"], self.table), pilot)
            rows = [dict(iteration=i, rate=r, displacement=d, ratio=d / target) for i, (r, d) in enumerate(history, 1)]
            m = dict(task=name, cell=e["cell"], unit=unit, reference=f"{unit}-{e['target']}", target=target, accepted=accepted,
                     reason="within the tolerance" if accepted else "no run within the tolerance", history=rows,
                     exponent=rule.last_exponent(history), plan=self.digest)
            if accepted:
                m.update(key=f"{name}-i{accepted}", rate=history[-1][0], displacement=history[-1][1], ratio=history[-1][1] / target)
            for h in rows:
                self.run(f"{name}-i{h['iteration']}", dict({k: e[k] for k in head}, lr=h["rate"], iteration=h["iteration"]),
                         h["displacement"], packets=h["iteration"] == accepted)
            matches[name] = m
            fu.save_json(self.path / "tasks" / name / "match.json", m)
        return matches

    def collect(self):
        store = fu.Store(self.path)
        try:
            return er.collect(store)
        finally:
            store.close()


class Collector(unittest.TestCase):
    def test_a_root_is_read_and_its_searches_are_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Root(temp)
            matches = root.fill()
            plan, records, pending, failed, searches = root.collect()
            self.assertEqual((len(records), pending, failed, set(searches)), (28, [], [], set(matches)))
            self.assertTrue(all(s["accepted"] for s in searches.values()))
            self.assertTrue(any(len(s["history"]) > 1 for s in searches.values()))
            # A matched cell is read from its accepted run, at the rate and the displacement of that run.
            for name, m in matches.items():
                self.assertEqual((records[name]["lr"], records[name]["nodes"][2][2], records[name]["ratio"]),
                                 (m["rate"], m["displacement"], m["ratio"]))
                self.assertLessEqual(abs(records[name]["ratio"] - 1), rule.TOLERANCE)
            orders, cells, diffs, moved = er.analyze(records, 2)
            # Rebind in percent of a cell with ``n`` valid outputs: n of 16, one more in half of the families.
            level = {c: 100 * (n + .5) / 16 for c, n in root.counts.items()}
            got = er.words(diffs)["contrasts"]
            for name, (hi, lo) in er.CONTRASTS.items():
                if hi in level and lo in level:
                    self.assertAlmostEqual(got[name]["mean"], level[hi] - level[lo], msg=name)
            self.assertAlmostEqual(er.words(diffs, forms.PRIMARY, +1)["contrasts"][er.NEAR]["mean"],
                                   level["adamw_ref"] - level["muon_at_adamw"])
            self.assertEqual(er.words(diffs)["reading"], "distance and family")
            self.assertAlmostEqual(moved["adamw_ref"], 24.5 * (1 + .002 + .002))
            self.assertLess(abs(moved["muon_at_adamw"] / moved["adamw_ref"] - 1), rule.TOLERANCE)
            self.assertLess(abs(moved["adamw_at_muon"] / moved["muon_ref"] - 1), rule.TOLERANCE)
            # The whole report, with this width given twice under the names of two new widths.
            out = Path(temp) / "out"
            with patch.object(sys, "argv", ["x", "--root", f"520m={temp}", "--out", str(out)]), \
                    contextlib.redirect_stdout(io.StringIO()) as text:
                er.main()
            result = fu.Store(out).load("readout.json")
            block = result["widths"]["520m"]
            self.assertTrue(block["complete"] and not block["not_matched"] and not block["low_fit"])
            self.assertEqual(block["reading"]["Rebind"]["reading"], "distance and family")
            self.assertEqual(block["matched"]["muon_at_adamw"]["units"], 4)
            self.assertEqual(block["matched"]["muon_at_adamw"]["of"], 4)
            self.assertAlmostEqual(block["pieces"]["native"], level["muon_ref"] - level["adamw_ref"])
            self.assertEqual((result["new_widths"]["widths"], result["new_widths"]["complete"]), (["520m"], False))
            self.assertEqual(result["new_widths"]["overall"], "replicated")
            self.assertIn("520m Rebind (registered) -> distance and family", text.getvalue())
            for name in ("runs.csv", "cells.csv", "contrasts.csv", "matching.csv"):
                self.assertTrue((out / "520m" / name).stat().st_size > 100)
            self.assertTrue((out / "new_widths" / "contrasts.csv").exists())
            lines = (out / "520m" / "matching.csv").read_text().splitlines()
            self.assertEqual(len(lines), 1 + sum(len(m["history"]) for m in matches.values()))
            self.assertEqual(sum(line.split(",")[8] == "1" for line in lines[1:]), 12)
            with self.assertRaises(ValueError):
                with patch.object(sys, "argv", ["x", "--root", f"130m={temp}", "--out", str(out)]), \
                        contextlib.redirect_stdout(io.StringIO()):
                    er.main()

    def test_unfinished_failed_and_unmatched_tasks(self):
        with tempfile.TemporaryDirectory() as temp:
            # The unflattened update cannot reach the target: its displacement does not depend on the rate.
            root = Root(temp, table=dict(LAW, p1=lambda r: 9.))
            skip = {"k2-s2026122802-m1-muon_at_adamw", "k0-s2026122801-m1-adamw_lr3e-4", "k2-s2026122802-m0-adamw_lr2e-4"}
            root.fill(skip)
            fu.save_json(root.path / "runs" / "k2-s2026122802-m0-adamw_lr2e-4" / "diverged.json", dict(error="x"))
            plan, records, pending, failed, searches = root.collect()
            self.assertEqual((sorted(pending), failed), (["k0-s2026122801-m1-adamw_lr3e-4", "k2-s2026122802-m1-muon_at_adamw"],
                                                         ["k2-s2026122802-m0-adamw_lr2e-4"]))
            lost = {n for n, s in searches.items() if s["accepted"] is None}
            self.assertEqual(lost, {n for n in plan["tasks"] if n.endswith("p1_at_adamw")})
            self.assertFalse(lost & set(records))
            orders, cells, diffs, moved = er.analyze(records, 2)
            self.assertNotIn("p1_at_adamw", cells)
            got = er.words(diffs)
            self.assertEqual((got["contrasts"][er.NEAR]["orders"], got["flattening"]), ([2026122801], er.UNREAD))
            self.assertIsNone(got["contrasts"][er.SLOPE])
            out = Path(temp) / "out"
            with patch.object(sys, "argv", ["x", "--root", f"520m={temp}", "--out", str(out)]), \
                    contextlib.redirect_stdout(io.StringIO()):
                er.main()
            block = fu.Store(out).load("readout.json")["widths"]["520m"]
            self.assertEqual((block["complete"], len(block["not_matched"]), len(block["pending"]), block["failed"]),
                             (False, 4, 2, failed))
            self.assertEqual(set(block["not_matched"].values()), {"no run within the tolerance"})

    def test_records_that_do_not_follow_the_rule_are_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Root(temp, first=dict(muon_at_adamw=5.3e-4), ladder=False, orders=ORDERS[:1])
            matches = root.fill()
            name = f"{PILOT}-muon_at_adamw"
            record, e = root.path / "tasks" / name / "match.json", root.plan["tasks"][name]
            head = {k: e[k] for k in ("rotation", "seed", "mirror", "block", "cell", "arm")}
            good = matches[name]

            def refused(why, m, runs=()):
                m = dict(m, exponent=rule.last_exponent([(x["rate"], x["displacement"]) for x in m["history"]]))
                fu.save_json(record, m)
                for i, rate, d in runs:
                    root.run(f"{name}-i{i}", dict(head, lr=rate, iteration=i), d)
                with self.assertRaisesRegex(ValueError, why):
                    root.collect()
                fu.save_json(record, good)
                for h in good["history"]:
                    root.run(f"{name}-i{h['iteration']}", dict(head, lr=h["rate"], iteration=h["iteration"]), h["displacement"])
            h = good["history"]
            self.assertEqual((len(h), good["accepted"]), (2, 2))
            # A rate on record that no run has.
            refused("disagrees with its runs", dict(good, history=[dict(h[0], rate=h[0]["rate"] * 1.01), h[1]]))
            # A first rate other than the registered one, with a run at that rate.
            rate = h[0]["rate"] * 1.05
            refused("registered rule", dict(good, history=[dict(h[0], rate=rate), h[1]]), [(1, rate, h[0]["displacement"])])
            # A second rate that the rule does not give, with a run at that rate inside the tolerance.
            rate, target = h[1]["rate"] * 1.02, good["target"]
            last = dict(h[1], rate=rate, displacement=target, ratio=1.)
            refused("registered rule", dict(good, rate=rate, displacement=target, ratio=1., history=[h[0], last]), [(2, rate, target)])
            # A run outside the tolerance named as the accepted one.
            refused("registered rule", dict(good, accepted=1, key=f"{name}-i1", rate=h[0]["rate"], displacement=h[0]["displacement"],
                                            ratio=h[0]["ratio"], history=h[:1]))
            # A search that stops before its accepted run and reports none, another target, and a record of another plan.
            refused("registered rule", dict(good, accepted=1, history=h))
            refused("registered rule", dict(good, target=good["target"] * 1.001))
            refused("another plan", dict(good, plan="another"))
            refused("another plan", dict(good, reference=f"{PILOT}-muon_ref"))
            # The record and the runs as they were are read again.
            self.assertEqual(len(root.collect()[1]), 6)
            # A run whose log holds another rate than its receipt.
            key = good["key"]
            packet = fu.Store(root.path).load(f"runs/{key}/step_2.json.gz")
            packet["metrics"][1]["lr"] *= 1.01
            packet["receipt"] = fu.digest([packet["identity"], "step_2", packet["metrics"]])
            fu.save_json(root.path / "runs" / key / "step_2.json.gz", packet)
            with self.assertRaises(ValueError):
                root.collect()


if __name__ == "__main__":
    unittest.main()
