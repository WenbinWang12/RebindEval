"""CPU checks of the edits between AdamW's end points: the states, the queue, and the pre-specified reading."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools.order_followup import ch_edit_adamw_report as ar, ch_edit_report as er
from tools.order_followup.test_ch_edit import toy

try:
    import torch
except ImportError:
    torch = None

CELLS = (("adamw", 1e-4), ("adamw", 2e-4), ("adamw", 3e-4))


@unittest.skipIf(torch is None, "needs pytorch")
class States(unittest.TestCase):
    def setUp(self):
        from tools.order_followup import ch_edit as ed, ch_edit_adamw as ea
        self.ed, self.ea = ed, ea
        self.base = toy(0)
        self.ends = {cell: toy(i + 1, self.base, .03 * (i + 1)) for i, cell in enumerate(CELLS)}
        self.groups = ed.members(self.base)
        self.hidden = self.groups["all"]

    def made(self, **recipe):
        state = self.ea.build(recipe, self.base, self.ends, self.groups)
        return state, self.ea.audit(recipe, state, self.base, self.ends, self.groups)

    def test_the_states_of_a_unit(self):
        ea, ed, recipes = self.ea, self.ed, self.ea.states()
        kinds = [r["kind"] for r in recipes.values()]
        self.assertEqual(kinds, ["end"] * 3 + ["scale"] * 6 + ["plant"] * 60)
        self.assertEqual((ea.CELLS, tuple(ea.PAIRS.values())), (CELLS, ((CELLS[0], CELLS[2]), (CELLS[0], CELLS[1]))))
        self.assertEqual((ea.SCALED, ea.ALPHAS, ea.GROUPS, ea.SOURCE), (CELLS[1:], ed.ALPHAS, ed.GROUPS, ed.SOURCE))
        self.assertTrue(set(ea.SMOKE) <= set(recipes))
        self.assertEqual({r["kind"] for k, r in recipes.items() if k in ea.SMOKE}, set(kinds))
        self.assertEqual(recipes["scale-adamw-lr3e-4-a0.75"], dict(kind="scale", cell=["adamw", 3e-4], alpha=.75))
        self.assertEqual(recipes["plant-Q2-hostF-d3.mlp"], dict(kind="plant", pair="Q2", host="F", group="d3.mlp"))
        self.assertNotIn("scale-adamw-lr1e-4-a0.5", recipes)
        self.assertEqual(ea.needs(recipes["end-adamw-lr2e-4"]), [CELLS[1]])
        self.assertEqual(ea.needs(recipes["plant-Q1-hostN-all"]), [CELLS[0], CELLS[2]])
        # The report names the states and their cells without importing the run code.
        self.assertEqual([ar.tag(c) for c in CELLS], [ea.tag(c) for c in CELLS])
        self.assertEqual(ea.tag(CELLS[0]), ed.tag(CELLS[0]))
        # The states that part G also holds carry its names and its recipes.
        shared = set(recipes) & set(ed.states())
        self.assertEqual(shared, {"end-adamw-lr1e-4"})
        self.assertEqual(recipes["end-adamw-lr1e-4"], ed.states()["end-adamw-lr1e-4"])

    def test_end_and_scale_are_those_of_part_g(self):
        cell = CELLS[2]
        end, far = self.made(kind="end", cell=list(cell))
        self.assertIs(end, self.ends[cell])
        for alpha in (.5, .75, 1.25):
            recipe = dict(kind="scale", cell=list(cell), alpha=alpha)
            state, moved = self.made(**recipe)
            same = self.ed.build(recipe, self.base, self.ends, self.groups)
            for n, x, y in zip(self.hidden, moved, far, strict=True):
                self.assertAlmostEqual(x, alpha * y, delta=1e-5 * y)
                self.assertTrue(torch.equal(state[n], same[n]))
            self.assertTrue(all(state[k] is end[k] for k in state if k not in self.hidden))
            self.assertEqual(state[self.hidden[0]].dtype, torch.float32)

    def test_plant(self):
        for pair, (n, f) in self.ea.PAIRS.items():
            near, far = self.ends[n], self.ends[f]
            for group in self.ea.GROUPS:
                inside = set(self.groups[group])
                for host, own, donor in (("N", near, far), ("F", far, near)):
                    state, moved = self.made(kind="plant", pair=pair, host=host, group=group)
                    self.assertTrue(all(state[k] is (donor if k in inside else own)[k] for k in state))
                    self.assertEqual(sum(state[k] is donor[k] for k in state), len(inside))
                    self.assertEqual(moved, self.ed.moved(state, self.base, self.hidden))
        whole, _ = self.made(kind="plant", pair="Q1", host="N", group="all")
        near, far = self.ends[CELLS[0]], self.ends[CELLS[2]]
        self.assertTrue(all(whole[k] is (far if k in self.hidden else near)[k] for k in whole))
        # The two pairs take their farther end point from different cells.
        other, _ = self.made(kind="plant", pair="Q2", host="N", group="all")
        self.assertIs(other[self.hidden[0]], self.ends[CELLS[1]][self.hidden[0]])

    def test_a_wrong_state_is_refused(self):
        ea = self.ea
        recipe = dict(kind="scale", cell=list(CELLS[1]), alpha=.5)
        state = ea.build(recipe, self.base, self.ends, self.groups)
        for wrong in (dict(recipe, alpha=.75), dict(kind="plant", pair="Q2", host="F", group="d1"),
                      dict(kind="end", cell=list(CELLS[1])), dict(kind="exchange", pair="Q1", which="adir_mlen")):
            with self.assertRaises(ValueError):
                ea.audit(wrong, state, self.base, self.ends, self.groups)
        with self.assertRaises(ValueError):
            ea.build(dict(kind="exchange", pair="Q1", which="adir_mlen"), self.base, self.ends, self.groups)
        planted = ea.build(dict(kind="plant", pair="Q1", host="N", group="d1"), self.base, self.ends, self.groups)
        for wrong in (dict(kind="plant", pair="Q1", host="N", group="d2"), dict(kind="plant", pair="Q1", host="F", group="d1"),
                      dict(kind="plant", pair="Q2", host="N", group="d1")):
            with self.assertRaises(ValueError):
                ea.audit(wrong, planted, self.base, self.ends, self.groups)
        broken = dict(planted, **{self.hidden[3]: planted[self.hidden[3]] * float("nan")})
        with self.assertRaises(ValueError):
            ea.audit(dict(kind="plant", pair="Q1", host="N", group="d1"), broken, self.base, self.ends, self.groups)
        short = {k: v for k, v in planted.items() if k != "model.norm.weight"}
        with self.assertRaises(ValueError):
            ea.audit(dict(kind="plant", pair="Q1", host="N", group="d1"), short, self.base, self.ends, self.groups)


@unittest.skipIf(torch is None, "needs pytorch")
class Queue(unittest.TestCase):
    def test_units_are_evaluated_once_and_only_when_their_end_points_exist(self):
        from tools.order_followup import ch_edit as ed, ch_edit_adamw as ea, ch_rates as rt
        ch = ea.ch
        base = toy(0)
        hidden = ed.members(base)["all"]
        source = dict(experiment=ea.SOURCE, jobs=rt.jobs(), panels={})
        plan = dict(source=ch.D(source), units=ea.units(source), states=ea.states(), panels={})
        self.assertEqual(list(plan["units"]), ["k0-s2026122801-m0", "k0-s2026122801-m1", "k2-s2026122802-m0", "k2-s2026122802-m1"])
        # The runs are those of the rate ladder, and the near end point is the run that part G read.
        for name, u in plan["units"].items():
            self.assertEqual(u["runs"], {ea.tag(c): f"{name}-{ea.tag(c)}" for c in CELLS})
            self.assertEqual(u["runs"]["adamw-lr1e-4"], ed.units(source)[name]["runs"]["adamw-lr1e-4"])
        with self.assertRaises(ValueError):
            ea.units(dict(jobs={k: e for k, e in rt.jobs().items() if e["lr"] != 2e-4}))
        calls = []

        def evaluate(reader, rtok, state, panel, grid, mirror):
            calls.append(mirror)
            value = float(sum(state[n].double().sum() for n in hidden))
            return value, dict(macro=dict(value=value), predictions=[{}] * 512), dict(sha256="g", rows=[{}] * 2048, pooled={}, by_family={})

        def keep(root, key, state, by_matrix=None):
            folder = root / "runs" / key
            folder.mkdir(parents=True, exist_ok=True)
            torch.save(state, folder / "weights_682.pt")
            receipt = dict(file="weights_682.pt", sha256=ed.file_sha(folder / "weights_682.pt"),
                           bytes=(folder / "weights_682.pt").stat().st_size)
            ch.run.save(folder / "step_682.json.gz", dict(
                meta=dict(key=key), monitor=.004, transfer=dict(macro=dict(old=1)), grid=dict(pooled=dict(old=2)),
                displacement=dict(by_matrix=by_matrix or ed.moved(state, base, hidden))))
            ch.run.save(folder / "done.json", dict(meta=dict(plan=plan["source"], key=key), result=dict(weights=receipt)))

        with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
            r, c = Path(temp) / "rates", Path(temp) / "edits"
            stack.enter_context(patch.dict(sys.modules, {"fcntl": SimpleNamespace(flock=lambda *a: None, LOCK_EX=2, LOCK_NB=4)}))
            for obj, name, fn in ((ch.tt, "checked", lambda t: {}), (ea, "build_plan", lambda r, t: plan),
                                  (ch.run, "setup", lambda: "cpu"), (ed, "stage", lambda training, device: (None, None, base)),
                                  (ed, "evaluate", evaluate), (ch, "get_panel", lambda *a, **kw: dict(rows=[{}] * 2048, monitor=[{}] * 256, transfer=[{}] * 512)),
                                  (torch.cuda, "get_device_name", lambda *a: "dummy")):
                stack.enter_context(patch.object(obj, name, fn))
            out = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            first, second = list(plan["units"])[:2]
            ends = {}
            for i, cell in enumerate(CELLS):
                ends[cell] = toy(10 + i, base, .03 * (i + 1))
                keep(r, plan["units"][first]["runs"][ea.tag(cell)], ends[cell])
            # The second unit lacks one end point, the others have none.
            for cell in CELLS[:2]:
                keep(r, plan["units"][second]["runs"][ea.tag(cell)], ends[cell])
            self.assertEqual([ed.ready(r, plan, n) for n in plan["units"]], [True, False, False, False])
            ea.worker(r, r, c, plan)
            self.assertEqual((len(calls), set(calls)), (69, {0}))
            self.assertEqual(out.getvalue().count("NOT READY"), 3)
            done = ch.run.load(c / "runs" / first / "done.json")
            self.assertEqual((sorted(done["result"]), done["names"]), (sorted(plan["states"]), hidden))
            self.assertEqual(sorted(done["sources"]), sorted(map(ea.tag, CELLS)))
            self.assertFalse((c / "runs" / second / "done.json").exists())
            groups = ed.members(base)
            for label, recipe in plan["states"].items():
                packet = ch.run.load(c / "runs" / first / (label + ".json.gz"))
                state = ea.build(recipe, base, ends, groups)
                self.assertAlmostEqual(packet["monitor"], float(sum(state[n].double().sum() for n in hidden)))
                self.assertEqual((packet["recipe"], packet["unit"], sorted(packet["sources"])),
                                 (recipe, first, sorted(ea.tag(x) for x in ea.needs(recipe))))
                self.assertEqual("stored" in packet, recipe["kind"] == "end")
                self.assertEqual(len(packet["displacement"]["by_matrix"]), 224)
                self.assertEqual(sorted(packet["displacement"]["by_group"]), sorted(ea.GROUPS))
            self.assertEqual(ch.run.load(c / "runs" / first / "end-adamw-lr3e-4.json.gz")["stored"],
                             dict(monitor=.004, macro=dict(old=1), pooled=dict(old=2)))
            # Nothing is evaluated twice. A unit that lost a state evaluates that state alone.
            calls.clear()
            ea.worker(r, r, c, plan)
            self.assertEqual(calls, [])
            (c / "runs" / first / "done.json").unlink()
            (c / "runs" / first / "plant-Q1-hostN-d3.json.gz").unlink()
            ea.worker(r, r, c, plan)
            self.assertEqual(len(calls), 1)
            # The second unit becomes ready with its third end point.
            calls.clear()
            keep(r, plan["units"][second]["runs"][ea.tag(CELLS[2])], ends[CELLS[2]])
            ea.worker(r, r, c, plan)
            self.assertEqual((len(calls), set(calls)), (69, {1}))
            # Weights that are not the kept ones, or not at the stored distance, stop the worker.
            third = list(plan["units"])[2]
            for cell in CELLS:
                keep(r, plan["units"][third]["runs"][ea.tag(cell)], ends[cell])
            key = plan["units"][third]["runs"][ea.tag(CELLS[1])]
            torch.save(ends[CELLS[0]], r / "runs" / key / "weights_682.pt")
            with self.assertRaisesRegex(ValueError, "differ from their receipt"):
                ea.worker(r, r, c, plan)
            keep(r, key, ends[CELLS[1]], by_matrix=[1.] * 224)
            with self.assertRaisesRegex(ValueError, "stored distance"):
                ea.worker(r, r, c, plan)
            keep(r, key, ends[CELLS[1]])
            ea.worker(r, r, c, plan)
            self.assertTrue((c / "runs" / third / "done.json").exists())


class Reading(unittest.TestCase):
    ORDERS = [(0, 2026122801), (2, 2026122802)]
    GROUPS = ("d1", "d2", "d3", "d4", "attn", "mlp", *(f"d{i}.{t}" for i in range(1, 5) for t in ("attn", "mlp")), "all")
    NEAR = 14.

    def plan(self):
        cells = [["adamw", 1e-4], ["adamw", 2e-4], ["adamw", 3e-4]]
        pairs = {"Q1": [cells[0], cells[2]], "Q2": [cells[0], cells[1]]}
        states = {"end-" + ar.tag(c): {} for c in cells}
        states.update({f"scale-{ar.tag(c)}-a{a:g}": {} for c in cells[1:] for a in (.5, .75, 1.25)})
        states.update({f"plant-{p}-host{h}-{g}": {} for p in pairs for g in self.GROUPS for h in "NF"})
        units = {f"k{k}-s{s}-m{m}": dict(rotation=k, seed=s, mirror=m) for k, s in self.ORDERS for m in (0, 1)}
        return dict(cells=cells, scaled=cells[1:], pairs=pairs, alphas=[.5, .75, 1., 1.25], groups=list(self.GROUPS),
                    states=states, units=units)

    def table(self, rebind, seen=95.):
        """An [order, family, measure] array with the given Rebind level, the class mirrored, and family scatter."""
        x = np.full((2, 16, len(ar.ALL)), 50.)
        spread = np.linspace(-1., 1., 16)[None, :] * np.array([[1.], [.5]])
        x[:, :, ar.ALL.index("Rebind")] = rebind + spread
        x[:, :, ar.ALL.index("neutral_C")] = rebind / 2 + spread
        x[:, :, ar.ALL.index(ar.MEASURES[2][0])] = 100. - rebind + spread
        x[:, :, ar.ALL.index("Seen")] = seen
        return x

    def world(self, depth, mlp=.75, gap=-8., seen=None, scale=None):
        """States in which planting a depth group moves Rebind by ``depth[g]`` in both hosts, ``mlp`` of it by the MLP matrices."""
        plan, x = self.plan(), {}
        effect = dict(zip(ar.PARTITIONS["depth"], depth))
        for g in self.GROUPS:
            if g in effect:
                continue
            share = {"attn": 1 - mlp, "mlp": mlp}.get(g.split(".")[-1], 1.)
            effect[g] = share * (gap if g in ("attn", "mlp", "all") else effect[g.split(".")[0]])
        far = {"adamw-lr3e-4": self.NEAR + gap, "adamw-lr2e-4": self.NEAR + gap / 2, "adamw-lr1e-4": self.NEAR}
        for label in plan["states"]:
            parts = label.split("-")
            if parts[0] == "end":
                x[label] = self.table(far["-".join(parts[1:])])
            elif parts[0] == "plant":
                pair, host, g = parts[1], parts[2], "-".join(parts[3:])
                size = 1. if pair == "Q1" else .5
                level = self.NEAR + size * effect[g] if host == "hostN" else self.NEAR + size * (gap - effect[g])
                x[label] = self.table(level, (seen or {}).get((pair, g), 95.))
            else:
                alpha, cell = float(parts[-1][1:]), "-".join(parts[1:-1])
                shift, s = (scale or {}).get((cell, alpha), (0., 95.))
                x[label] = self.table(far[cell] + shift, s)
        extra = {}
        for unit in plan["units"]:
            for label in plan["states"]:
                move = {"3e-4": 65., "2e-4": 45.}.get(label.split("lr")[-1].split("-a")[0][:4], 25.)
                extra[unit, label] = dict(monitor=.004, norm=move, by_group={g: move * (2. if g == "d1" else 1.) for g in self.GROUPS},
                                          stored=None)
        return plan, x, extra

    def located(self, depth, **kw):
        plan, x, extra = self.world(depth, **kw)
        return ar.transplant(plan, self.ORDERS, x, extra)

    def test_transplant_words_are_those_of_part_g(self):
        for depth, word in (((-8., 0., 0., 0.), "concentrated in d1"), ((-2., -2., -2., -2.), "spread"),
                            ((0., 0., 0., 0.), "not located"), ((0., 0., -8., 0.), "concentrated in d3")):
            with self.subTest(depth=depth):
                got = self.located(depth)
                for pair in ("Q1", "Q2"):
                    self.assertEqual(got[pair]["measures"]["Rebind"]["partitions"]["depth"]["verdict"], word)
                    # The class of part E rises where Rebind falls and gets the same word.
                    self.assertEqual(got[pair]["measures"][ar.MEASURES[2][0]]["partitions"]["depth"]["verdict"], word)
        got = self.located((-8., 0., 0., 0.))
        v = got["Q1"]["measures"]["Rebind"]
        self.assertEqual(v["partitions"]["type"]["verdict"], "concentrated in mlp")
        for k in "esn":
            self.assertAlmostEqual(v["groups"]["d1"][k]["mean"], -8.)
        self.assertAlmostEqual(v["groups"]["d1.mlp"]["e"]["mean"], -6.)
        self.assertAlmostEqual(v["groups"]["attn"]["e"]["mean"], -2.)
        self.assertAlmostEqual(v["partitions"]["depth"]["sum_of_effects"]["mean"], -8.)
        self.assertAlmostEqual(v["native"]["mean"], -8.)
        self.assertAlmostEqual(v["other_parameters"]["mean"], 0.)
        # The second pair lies half as far apart.
        self.assertAlmostEqual(got["Q2"]["measures"]["Rebind"]["native"]["mean"], -4.)
        self.assertAlmostEqual(got["Q2"]["measures"]["Rebind"]["groups"]["d1"]["e"]["mean"], -4.)
        self.assertEqual(got["Q1"]["displacement"]["d1"], dict(near=50., far=130., ratio=2.6))
        self.assertEqual(got["Q2"]["displacement"]["mlp"], dict(near=25., far=45., ratio=1.8))

    def test_against_part_g_and_predictions(self):
        cases = (((-8., 0., 0., 0.), .75, ar.SAME, ("supported", "supported")),
                 ((0., 0., -8., 0.), .75, ar.OTHER, ("interval includes zero", "supported")),
                 ((-8., 0., 0., 0.), .25, ar.OTHER, ("supported", "contradicted")),
                 ((-2., -2., -2., -2.), .75, ar.OPEN, ("supported", "supported")),
                 ((-8., 0., 0., 0.), .5, ar.OPEN, ("supported", "direction")))
        for depth, mlp, word, (first, second) in cases:
            with self.subTest(depth=depth, mlp=mlp):
                v = self.located(depth, mlp=mlp)["Q1"]["measures"]["Rebind"]
                self.assertEqual(v["against_part_G"], word)
                self.assertIn(first, v["predicted"]["L1"]["verdict"])
                self.assertIn(second, v["predicted"]["L2"]["verdict"])
        v = self.located((-8., 0., 0., 0.))["Q1"]["measures"]["Rebind"]
        self.assertAlmostEqual(v["predicted"]["L1"]["mean"], -8.)
        self.assertAlmostEqual(v["predicted"]["L2"]["mean"], -4.)
        # On the class of part E the predicted signs are reversed.
        w = self.located((-8., 0., 0., 0.))["Q1"]["measures"][ar.MEASURES[2][0]]
        self.assertEqual((w["against_part_G"], w["predicted"]["L1"]["verdict"]), (ar.SAME, "supported"))
        self.assertAlmostEqual(w["predicted"]["L2"]["mean"], 4.)
        self.assertEqual(ar.FOUND, dict(depth="d1", type="mlp"))
        self.assertTrue(set(ar.FOUND) == set(ar.PARTITIONS) and all(g in ar.PARTITIONS[k] for k, g in ar.FOUND.items()))

    def test_transplant_gates(self):
        v = self.located((-8., 0., 0., 0.), gap=0.)["Q1"]["measures"]["Rebind"]
        self.assertEqual((v["partitions"]["depth"]["verdict"], v["against_part_G"]), (ar.NO_GAP, ar.NO_GAP))
        got = self.located((-8., 0., 0., 0.), seen={("Q1", "d2"): 60.})
        v = got["Q1"]["measures"]["Rebind"]
        self.assertEqual(v["partitions"]["depth"]["verdict"], "not readable, a transplant lost the fit")
        self.assertEqual(v["partitions"]["depth"]["low_fit"], ["d2"])
        self.assertEqual(v["partitions"]["type"]["verdict"], "concentrated in mlp")
        self.assertEqual(v["against_part_G"], ar.OPEN)
        # The other pair is read on its own states.
        self.assertEqual(got["Q2"]["measures"]["Rebind"]["against_part_G"], ar.SAME)

    def test_compare(self):
        def parts(depth, kind):
            return dict(depth=dict(verdict=depth), type=dict(verdict=kind))
        self.assertEqual(ar.compare(parts("concentrated in d1", "concentrated in mlp")), ar.SAME)
        self.assertEqual(ar.compare(parts("concentrated in d1", "spread")), ar.OPEN)
        self.assertEqual(ar.compare(parts("not located", "not resolved")), ar.OPEN)
        self.assertEqual(ar.compare(parts("concentrated in d1", "concentrated in attn")), ar.OTHER)
        self.assertEqual(ar.compare(parts("concentrated in d4", "not readable, a transplant lost the fit")), ar.OTHER)
        self.assertEqual(ar.compare(parts(ar.NO_GAP, ar.NO_GAP)), ar.NO_GAP)

    def test_scaling(self):
        plan, x, extra = self.world((-8., 0., 0., 0.), scale={("adamw-lr3e-4", .75): (3., 92.), ("adamw-lr3e-4", .5): (5., 60.),
                                                              ("adamw-lr2e-4", .5): (4., 70.), ("adamw-lr2e-4", 1.25): (-2., 95.)})
        got = ar.scaling(plan, self.ORDERS, x, extra)
        self.assertEqual(sorted(got), ["adamw-lr2e-4", "adamw-lr3e-4"])
        self.assertEqual(got["adamw-lr3e-4"]["measures"]["Rebind"], dict(verdict="overshoot", at=[.75]))
        # A gain where the fit is lost does not count, and no gain is none.
        self.assertEqual(got["adamw-lr2e-4"]["measures"]["Rebind"]["verdict"], "no overshoot shown")
        rows = got["adamw-lr3e-4"]["rows"]
        self.assertIsNone(rows[1.]["minus_end"])
        self.assertAlmostEqual(rows[.75]["minus_end"]["Rebind"]["mean"], 3.)
        self.assertAlmostEqual(rows[1.25]["minus_end"]["Rebind"]["mean"], 0.)
        self.assertEqual((rows[1.]["label"], rows[.5]["label"]), ("end-adamw-lr3e-4", "scale-adamw-lr3e-4-a0.5"))
        # Next to the near end point: the gap of the pair at alpha 1, and what is left of it at a shorter displacement.
        self.assertAlmostEqual(rows[1.]["minus_near"]["Rebind"]["mean"], -8.)
        self.assertAlmostEqual(rows[.5]["minus_near"]["Rebind"]["mean"], -3.)
        self.assertAlmostEqual(got["adamw-lr2e-4"]["rows"][1.25]["minus_near"]["Rebind"]["mean"], -6.)
        self.assertEqual((rows[.5]["displacement"], rows[.5]["level"]["Seen"]), (65., 60.))
        self.assertEqual(got["adamw-lr3e-4"]["measures"][ar.MEASURES[2][0]]["verdict"], "overshoot")

    def test_the_shared_pieces_of_part_g_read_this_plan(self):
        plan, x, _ = self.world((-8., 0., 0., 0.))
        tables = {(unit, label): x[label][0] for unit in plan["units"] for label in plan["states"]}
        keep, got = er.arrays(plan, tables)
        self.assertEqual((keep, got["end-adamw-lr3e-4"].shape), (self.ORDERS, (2, 16, len(ar.ALL))))
        del tables["k2-s2026122802-m1", "plant-Q2-hostF-all"]
        self.assertEqual(er.arrays(plan, tables)[0], self.ORDERS[:1])
        self.assertEqual(ar.needs(plan, dict(cell=["adamw", 3e-4])), ["adamw-lr3e-4"])
        self.assertEqual(ar.needs(plan, dict(pair="Q2")), ["adamw-lr1e-4", "adamw-lr2e-4"])


if __name__ == "__main__":
    unittest.main()
