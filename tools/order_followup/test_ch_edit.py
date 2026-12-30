"""CPU checks of the edits of kept end points: the states, the queue, and the pre-specified reading."""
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

from tools.order_followup import ch_edit_report as er

try:
    import torch
except ImportError:
    torch = None

ATTN, MLP = ("q_proj", "k_proj", "v_proj", "o_proj"), ("gate_proj", "up_proj", "down_proj")
CELLS = (("adamw", 1e-4), ("muon", 5e-4), ("muon", 1e-3))


def toy(seed, base=None, step=.05):
    """A state dictionary with the names of the 300M model and small tensors. With ``base``, a point near it."""
    g = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return torch.randn(*shape, generator=g)
    out = {"model.embed_tokens.weight": draw(5, 4)}
    for layer in range(32):
        for m in ATTN:
            out[f"model.layers.{layer}.self_attn.{m}.weight"] = draw(2, 3)
        for m in MLP:
            out[f"model.layers.{layer}.mlp.{m}.weight"] = draw(3, 2)
        out[f"model.layers.{layer}.input_layernorm.weight"] = draw(2)
    out["model.norm.weight"], out["lm_head.weight"] = draw(2), draw(5, 4)
    return out if base is None else {k: base[k] + step * v for k, v in out.items()}


@unittest.skipIf(torch is None, "needs pytorch")
class States(unittest.TestCase):
    def setUp(self):
        from tools.order_followup import ch_edit as ed
        self.ed = ed
        self.base = toy(0)
        self.ends = {cell: toy(i + 1, self.base, .03 * (i + 1)) for i, cell in enumerate(CELLS)}
        self.groups = ed.members(self.base)
        self.hidden = self.groups["all"]

    def made(self, **recipe):
        state = self.ed.build(recipe, self.base, self.ends, self.groups)
        return state, self.ed.audit(recipe, state, self.base, self.ends, self.groups)

    def test_the_states_of_a_unit(self):
        ed, recipes = self.ed, self.ed.states()
        kinds = [r["kind"] for r in recipes.values()]
        self.assertEqual(kinds, ["end"] * 3 + ["exchange"] * 4 + ["scale"] * 9 + ["plant"] * 60)
        self.assertEqual((ed.CELLS, tuple(ed.PAIRS.values())), (CELLS, ((CELLS[0], CELLS[2]), (CELLS[0], CELLS[1]))))
        self.assertEqual(len(ed.GROUPS), 15)
        self.assertTrue(set(ed.SMOKE) <= set(recipes))
        self.assertEqual({r["kind"] for k, r in recipes.items() if k in ed.SMOKE}, set(kinds))
        self.assertEqual(recipes["scale-muon-lr1e-3-a0.75"], dict(kind="scale", cell=["muon", 1e-3], alpha=.75))
        self.assertEqual(recipes["plant-P2-hostM-d3.mlp"], dict(kind="plant", pair="P2", host="M", group="d3.mlp"))
        self.assertEqual(ed.needs(recipes["end-muon-lr5e-4"]), [CELLS[1]])
        self.assertEqual(ed.needs(recipes["exchange-P1-adir_mlen"]), [CELLS[0], CELLS[2]])
        # The report names the states and their cells without importing the run code.
        self.assertEqual([er.tag(c) for c in CELLS], [ed.tag(c) for c in CELLS])
        self.assertEqual(set(er.PARTITIONS["depth"] + er.PARTITIONS["type"]) | {"all"},
                         {g for g in ed.GROUPS if "." not in g})

    def test_groups(self):
        g = self.groups
        self.assertEqual(len(self.hidden), 224)
        self.assertEqual(g["d1"], [n for n in self.hidden if int(n.split(".")[2]) < 8])
        self.assertEqual(g["d4"], [n for n in self.hidden if int(n.split(".")[2]) >= 24])
        self.assertEqual(g["attn"], [n for n in self.hidden if ".self_attn." in n])
        self.assertEqual(g["d2.mlp"], [n for n in self.hidden if 8 <= int(n.split(".")[2]) < 16 and ".mlp." in n])
        for partition in (("d1", "d2", "d3", "d4"), ("attn", "mlp"), tuple(x for x in g if "." in x)):
            self.assertEqual(sorted(n for x in partition for n in g[x]), sorted(self.hidden))
        short = {k: v for k, v in self.base.items() if k != "model.layers.31.mlp.up_proj.weight"}
        with self.assertRaises(ValueError):
            self.ed.members(short)

    def test_end_and_scale(self):
        cell = CELLS[2]
        end, far = self.made(kind="end", cell=list(cell))
        self.assertIs(end, self.ends[cell])
        for alpha in (.5, .75, 1.25):
            state, moved = self.made(kind="scale", cell=list(cell), alpha=alpha)
            for n, x, y in zip(self.hidden, moved, far, strict=True):
                self.assertAlmostEqual(x, alpha * y, delta=1e-5 * y)
                self.assertTrue(torch.allclose(state[n] - self.base[n], alpha * (end[n] - self.base[n]), atol=1e-6))
            self.assertTrue(all(state[k] is end[k] for k in state if k not in self.hidden))
            self.assertEqual(state[self.hidden[0]].dtype, torch.float32)
        self.assertFalse(any(torch.equal(self.ends[cell][n], self.base[n]) for n in self.hidden))

    def test_exchange(self):
        a, m = self.ends[CELLS[0]], self.ends[CELLS[2]]
        length = {id(x): self.ed.moved(x, self.base, self.hidden) for x in (a, m)}
        for which, host, other in (("mdir_alen", m, a), ("adir_mlen", a, m)):
            state, moved = self.made(kind="exchange", pair="P1", which=which)
            for n, x, y in zip(self.hidden, moved, length[id(other)], strict=True):
                self.assertAlmostEqual(x, y, delta=1e-5 * y)
                d, e = (state[n] - self.base[n]).flatten(), (host[n] - self.base[n]).flatten()
                self.assertGreater(float(d @ e / (d.norm() * e.norm())), 1 - 1e-6)
            self.assertTrue(all(state[k] is host[k] for k in state if k not in self.hidden))
        # The two end points of the toy pair differ in length by about three, so the exchange changes the state.
        self.assertGreater(sum(length[id(m)]) / sum(length[id(a)]), 2.)
        still = {**self.ends, CELLS[2]: {**m, self.hidden[5]: self.base[self.hidden[5]]}}
        with self.assertRaises(ValueError):
            self.ed.build(dict(kind="exchange", pair="P1", which="mdir_alen"), self.base, still, self.groups)

    def test_plant(self):
        a, m = self.ends[CELLS[0]], self.ends[CELLS[1]]
        for group in self.ed.GROUPS:
            inside = set(self.groups[group])
            for host, own, donor in (("A", a, m), ("M", m, a)):
                state, _ = self.made(kind="plant", pair="P2", host=host, group=group)
                self.assertTrue(all(state[k] is (donor if k in inside else own)[k] for k in state))
                self.assertEqual(sum(state[k] is donor[k] for k in state), len(inside))
        whole, _ = self.made(kind="plant", pair="P2", host="A", group="all")
        self.assertTrue(all(whole[k] is (m if k in self.hidden else a)[k] for k in whole))

    def test_a_wrong_state_is_refused(self):
        ed = self.ed
        recipe = dict(kind="scale", cell=list(CELLS[1]), alpha=.5)
        state = ed.build(recipe, self.base, self.ends, self.groups)
        for wrong in (dict(recipe, alpha=.75), dict(kind="exchange", pair="P2", which="adir_mlen"),
                      dict(kind="plant", pair="P2", host="M", group="d1"), dict(kind="end", cell=list(CELLS[1]))):
            with self.assertRaises(ValueError):
                ed.audit(wrong, state, self.base, self.ends, self.groups)
        planted = ed.build(dict(kind="plant", pair="P1", host="A", group="d1"), self.base, self.ends, self.groups)
        with self.assertRaises(ValueError):
            ed.audit(dict(kind="plant", pair="P1", host="A", group="d2"), planted, self.base, self.ends, self.groups)
        broken = dict(state, **{self.hidden[3]: state[self.hidden[3]] * float("nan")})
        with self.assertRaises(ValueError):
            ed.audit(recipe, broken, self.base, self.ends, self.groups)
        far = ed.distance(ed.audit(recipe, state, self.base, self.ends, self.groups), self.groups)
        self.assertAlmostEqual(far["norm"], math.sqrt(sum(x * x for x in far["by_matrix"])))
        self.assertAlmostEqual(far["norm"] ** 2, sum(far["by_group"][g] ** 2 for g in ("d1", "d2", "d3", "d4")))
        self.assertAlmostEqual(far["by_group"]["all"], far["norm"])
        self.assertAlmostEqual(far["by_group"]["attn"] ** 2, sum(far["by_group"][f"d{i}.attn"] ** 2 for i in range(1, 5)))


@unittest.skipIf(torch is None, "needs pytorch")
class Queue(unittest.TestCase):
    def test_units_are_evaluated_once_and_only_when_their_end_points_exist(self):
        from tools.order_followup import ch_edit as ed, ch_rates as rt
        ch = ed.ch
        base = toy(0)
        hidden = ed.members(base)["all"]
        source = dict(experiment=ed.SOURCE, jobs=rt.jobs(), panels={})
        plan = dict(source=ch.D(source), units=ed.units(source), states=ed.states(), panels={})
        self.assertEqual(list(plan["units"]), ["k0-s2026122801-m0", "k0-s2026122801-m1", "k2-s2026122802-m0", "k2-s2026122802-m1"])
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
            for obj, name, fn in ((ch.tt, "checked", lambda t: {}), (ed, "build_plan", lambda r, t: plan),
                                  (ch.run, "setup", lambda: "cpu"), (ed, "stage", lambda training, device: (None, None, base)),
                                  (ed, "evaluate", evaluate), (ch, "get_panel", lambda *a, **kw: dict(rows=[{}] * 2048, monitor=[{}] * 256, transfer=[{}] * 512)),
                                  (torch.cuda, "get_device_name", lambda *a: "dummy")):
                stack.enter_context(patch.object(obj, name, fn))
            out = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            first, second = list(plan["units"])[:2]
            ends = {}
            for i, cell in enumerate(CELLS):
                ends[cell] = toy(10 + i, base, .03 * (i + 1))
                keep(r, plan["units"][first]["runs"][ed.tag(cell)], ends[cell])
            # The second unit lacks one end point, the others have none.
            for cell in CELLS[:2]:
                keep(r, plan["units"][second]["runs"][ed.tag(cell)], ends[cell])
            self.assertEqual([ed.ready(r, plan, n) for n in plan["units"]], [True, False, False, False])
            ed.worker(r, r, c, plan)
            self.assertEqual((len(calls), set(calls)), (76, {0}))
            self.assertEqual(out.getvalue().count("NOT READY"), 3)
            done = ch.run.load(c / "runs" / first / "done.json")
            self.assertEqual((sorted(done["result"]), done["names"]), (sorted(plan["states"]), hidden))
            self.assertEqual(sorted(done["sources"]), sorted(map(ed.tag, CELLS)))
            self.assertFalse((c / "runs" / second / "done.json").exists())
            groups = ed.members(base)
            for label, recipe in plan["states"].items():
                packet = ch.run.load(c / "runs" / first / (label + ".json.gz"))
                state = ed.build(recipe, base, ends, groups)
                self.assertAlmostEqual(packet["monitor"], float(sum(state[n].double().sum() for n in hidden)))
                self.assertEqual((packet["recipe"], packet["unit"], sorted(packet["sources"])),
                                 (recipe, first, sorted(ed.tag(x) for x in ed.needs(recipe))))
                self.assertEqual("stored" in packet, recipe["kind"] == "end")
                self.assertEqual(len(packet["displacement"]["by_matrix"]), 224)
            self.assertEqual(ch.run.load(c / "runs" / first / "end-muon-lr1e-3.json.gz")["stored"],
                             dict(monitor=.004, macro=dict(old=1), pooled=dict(old=2)))
            # Nothing is evaluated twice. A unit that lost a state evaluates that state alone.
            calls.clear()
            ed.worker(r, r, c, plan)
            self.assertEqual(calls, [])
            (c / "runs" / first / "done.json").unlink()
            (c / "runs" / first / "plant-P1-hostA-d3.json.gz").unlink()
            ed.worker(r, r, c, plan)
            self.assertEqual(len(calls), 1)
            # The second unit becomes ready with its third end point.
            calls.clear()
            keep(r, plan["units"][second]["runs"][ed.tag(CELLS[2])], ends[CELLS[2]])
            ed.worker(r, r, c, plan)
            self.assertEqual((len(calls), set(calls)), (76, {1}))
            # Weights that are not the kept ones, or not at the stored distance, stop the worker.
            third = list(plan["units"])[2]
            for cell in CELLS:
                keep(r, plan["units"][third]["runs"][ed.tag(cell)], ends[cell])
            key = plan["units"][third]["runs"][ed.tag(CELLS[1])]
            torch.save(ends[CELLS[0]], r / "runs" / key / "weights_682.pt")
            with self.assertRaisesRegex(ValueError, "differ from their receipt"):
                ed.worker(r, r, c, plan)
            keep(r, key, ends[CELLS[1]], by_matrix=[1.] * 224)
            with self.assertRaisesRegex(ValueError, "stored distance"):
                ed.worker(r, r, c, plan)
            keep(r, key, ends[CELLS[1]])
            ed.worker(r, r, c, plan)
            self.assertTrue((c / "runs" / third / "done.json").exists())


class Reading(unittest.TestCase):
    ORDERS = [(0, 2026122801), (2, 2026122802)]
    GROUPS = ("d1", "d2", "d3", "d4", "attn", "mlp", *(f"d{i}.{t}" for i in range(1, 5) for t in ("attn", "mlp")), "all")

    def plan(self):
        cells = [["adamw", 1e-4], ["muon", 5e-4], ["muon", 1e-3]]
        pairs = {"P1": [cells[0], cells[2]], "P2": [cells[0], cells[1]]}
        states = {"end-" + er.tag(c): {} for c in cells}
        states.update({f"exchange-{p}-{w}": {} for p in pairs for w in ("mdir_alen", "adir_mlen")})
        states.update({f"scale-{er.tag(c)}-a{a:g}": {} for c in cells for a in (.5, .75, 1.25)})
        states.update({f"plant-{p}-host{h}-{g}": {} for p in pairs for g in self.GROUPS for h in "AM"})
        units = {f"k{k}-s{s}-m{m}": dict(rotation=k, seed=s, mirror=m) for k, s in self.ORDERS for m in (0, 1)}
        return dict(cells=cells, pairs=pairs, alphas=[.5, .75, 1., 1.25], groups=list(self.GROUPS), states=states, units=units)

    def table(self, rebind, seen=95.):
        """An [order, family, measure] array with the given Rebind level, the class mirrored, and family scatter."""
        x = np.full((2, 16, len(er.ALL)), 50.)
        spread = np.linspace(-1., 1., 16)[None, :] * np.array([[1.], [.5]])
        x[:, :, er.ALL.index("Rebind")] = rebind + spread
        x[:, :, er.ALL.index("neutral_C")] = rebind / 2 + spread
        x[:, :, er.ALL.index(er.MEASURES[2][0])] = 100. - rebind + spread
        x[:, :, er.ALL.index("Seen")] = seen
        return x

    def world(self, effect, gap=-8., seen=None, scale=None, exchange=None):
        """States in which planting a depth group moves Rebind by ``effect[g]`` in both hosts, additively."""
        plan, x, a = self.plan(), {}, 14.
        effect = dict(zip(er.PARTITIONS["depth"], effect))
        for g in self.GROUPS:
            if g in effect:
                e = effect[g]
            elif g == "all":
                e = gap
            elif g in ("attn", "mlp"):
                e = gap * (.75 if g == "attn" else .25)
            else:
                e = effect[g.split(".")[0]] * (.75 if g.endswith("attn") else .25)
            effect[g] = e
        for label in plan["states"]:
            parts = label.split("-")
            if parts[0] == "end":
                x[label] = self.table(a if parts[1] == "adamw" else a + gap)
            elif parts[0] == "plant":
                host, g = parts[2], "-".join(parts[3:])
                x[label] = self.table((a if host == "hostA" else a + gap) + (1 if host == "hostA" else -1) * effect[g],
                                      (seen or {}).get(g, 95.))
            elif parts[0] == "scale":
                alpha, cell = float(parts[-1][1:]), "-".join(parts[1:-1])
                level = a if cell.startswith("adamw") else a + gap
                x[label] = self.table(level + (scale or {}).get((cell, alpha), (0., 95.))[0], (scale or {}).get((cell, alpha), (0., 95.))[1])
            else:
                level, s = (exchange or {}).get(parts[2], (a + gap / 2, 95.))
                x[label] = self.table(level, s)
        extra = {}
        for unit in plan["units"]:
            for label in plan["states"]:
                far = 50. if "muon-lr1e-3" in label else 25.
                by_group = {g: far * (2. if g == "d3" and "muon" in label else 1.) for g in self.GROUPS}
                extra[unit, label] = dict(monitor=.004, norm=far, by_group=by_group, stored=None)
        return plan, x, extra

    def located(self, effect, **kw):
        plan, x, extra = self.world(effect, **kw)
        return er.transplant(plan, self.ORDERS, x, extra)

    def test_transplant_words(self):
        for effect, word in (((-0., -0., -8., -0.), "concentrated in d3"), ((-2., -2., -2., -2.), "spread"),
                             ((-4., -4., 0., 0.), "spread"), ((0., 0., 0., 0.), "not located"), ((2., 2., 2., 2.), "not located")):
            with self.subTest(effect=effect):
                got = self.located(effect)
                self.assertEqual(got["P1"]["measures"]["Rebind"]["partitions"]["depth"]["verdict"], word)
                # The class of part E rises where Rebind falls and gets the same word.
                self.assertEqual(got["P1"]["measures"][er.MEASURES[2][0]]["partitions"]["depth"]["verdict"], word)
        got = self.located((0., 0., -8., 0.))["P1"]["measures"]["Rebind"]
        self.assertEqual(got["partitions"]["type"]["verdict"], "concentrated in attn")
        self.assertAlmostEqual(got["groups"]["d3"]["e"]["mean"], -8.)
        self.assertAlmostEqual(got["groups"]["d3"]["s"]["mean"], -8.)
        self.assertAlmostEqual(got["groups"]["d3"]["n"]["mean"], -8.)
        self.assertAlmostEqual(got["groups"]["d3.attn"]["e"]["mean"], -6.)
        self.assertAlmostEqual(got["partitions"]["depth"]["sum_of_effects"]["mean"], -8.)
        self.assertAlmostEqual(got["native"]["mean"], -8.)
        self.assertAlmostEqual(got["other_parameters"]["mean"], 0.)

    def test_transplant_gates(self):
        self.assertEqual(self.located((0., 0., -8., 0.), gap=0.)["P1"]["measures"]["Rebind"]["partitions"]["depth"]["verdict"],
                         "no gap in these runs")
        got = self.located((0., 0., -8., 0.), seen={"d2": 60.})["P1"]
        self.assertEqual(got["measures"]["Rebind"]["partitions"]["depth"]["verdict"], "not readable, a transplant lost the fit")
        self.assertEqual(got["measures"]["Rebind"]["partitions"]["depth"]["low_fit"], ["d2"])
        self.assertEqual(got["measures"]["Rebind"]["partitions"]["type"]["verdict"], "concentrated in attn")

    def test_one_group_that_is_not_apart_from_the_rest(self):
        # One group carries an effect, and a second group has the same mean with an interval that includes zero.
        plan, x, extra = self.world((0., 0., -3., 0.))
        noise = np.zeros((2, 16, len(er.ALL)))
        noise[:, :, er.ALL.index("Rebind")] = np.tile(np.array([40., -46.] * 8), (2, 1))
        for host, sign in (("A", 1), ("M", -1)):
            x[f"plant-P1-host{host}-d1"] = x[f"plant-P1-host{host}-d1"] + sign * noise
        got = er.transplant(plan, self.ORDERS, x, extra)["P1"]["measures"]["Rebind"]
        self.assertAlmostEqual(got["groups"]["d1"]["e"]["mean"], -3.)
        self.assertEqual(got["partitions"]["depth"]["verdict"], "not resolved")

    def test_prediction(self):
        met = er.prediction(self.located((0., 0., -8., 0.)))
        self.assertEqual((met["largest_ratio"], met["most_negative_effect"], met["met"]), ("d3", "d3", True))
        self.assertAlmostEqual(met["ratio"]["d3"], 4.)
        self.assertAlmostEqual(met["ratio"]["d1"], 2.)
        other = er.prediction(self.located((-8., 0., 0., 0.)))
        self.assertEqual((other["most_negative_effect"], other["met"]), ("d1", False))

    def test_scaling(self):
        plan, x, extra = self.world((0., 0., -8., 0.), scale={("muon-lr1e-3", .75): (3., 92.), ("muon-lr1e-3", .5): (5., 60.),
                                                              ("muon-lr5e-4", .5): (4., 70.), ("adamw-lr1e-4", 1.25): (-2., 95.)})
        got = er.scaling(plan, self.ORDERS, x, extra)
        self.assertEqual(got["muon-lr1e-3"]["measures"]["Rebind"], dict(verdict="overshoot", at=[.75]))
        # A gain where the fit is lost does not count, and no gain is none.
        self.assertEqual(got["muon-lr5e-4"]["measures"]["Rebind"]["verdict"], "no overshoot shown")
        self.assertEqual(got["adamw-lr1e-4"]["measures"]["Rebind"]["verdict"], "no overshoot shown")
        rows = got["muon-lr1e-3"]["rows"]
        self.assertIsNone(rows[1.]["minus_end"])
        self.assertAlmostEqual(rows[.75]["minus_end"]["Rebind"]["mean"], 3.)
        self.assertAlmostEqual(rows[1.25]["minus_end"]["Rebind"]["mean"], 0.)
        self.assertEqual((rows[1.]["label"], rows[.5]["label"]), ("end-muon-lr1e-3", "scale-muon-lr1e-3-a0.5"))
        self.assertAlmostEqual(got["adamw-lr1e-4"]["rows"][1.25]["minus_end"]["Rebind"]["mean"], -2.)
        self.assertEqual(got["muon-lr1e-3"]["measures"][er.MEASURES[2][0]]["verdict"], "overshoot")

    def test_exchange(self):
        # A at 14 and M at 6. The state with Muon's direction decides the level: direction.
        for states, word in ((dict(mdir_alen=(6., 95.), adir_mlen=(14., 95.)), "direction"),
                             (dict(mdir_alen=(14., 95.), adir_mlen=(6., 95.)), "length"),
                             (dict(mdir_alen=(10., 95.), adir_mlen=(10., 95.)), "direction and length"),
                             (dict(mdir_alen=(6., 95.), adir_mlen=(14., 70.)), "not readable, an exchanged end point lost the fit")):
            with self.subTest(word=word):
                plan, x, extra = self.world((0., 0., -8., 0.), exchange=states)
                got = er.exchange(plan, self.ORDERS, x)["P1"]
                self.assertEqual(got["measures"]["Rebind"]["verdict"], word)
                self.assertAlmostEqual(got["measures"]["Rebind"]["native"]["mean"], -8.)
                self.assertAlmostEqual(got["measures"]["Rebind"]["direction"]["mean"] + got["measures"]["Rebind"]["length"]["mean"], -8.)
        plan, x, extra = self.world((0., 0., -8., 0.), gap=0.)
        self.assertEqual(er.exchange(plan, self.ORDERS, x)["P2"]["measures"]["Rebind"]["verdict"], "no native gap in these runs")

    def test_orders_need_both_mirrors(self):
        plan, x, _ = self.world((0., 0., -8., 0.))
        tables = {(unit, label): x[label][0] for unit in plan["units"] for label in plan["states"]}
        keep, got = er.arrays(plan, tables)
        self.assertEqual((keep, got["end-adamw-lr1e-4"].shape), (self.ORDERS, (2, 16, len(er.ALL))))
        del tables["k2-s2026122802-m1", "plant-P2-hostM-all"]
        keep, got = er.arrays(plan, tables)
        self.assertEqual((keep, got["end-adamw-lr1e-4"].shape), (self.ORDERS[:1], (1, 16, len(er.ALL))))
        self.assertEqual(er.arrays(plan, {k: v for k, v in tables.items() if k[0].endswith("m0")}), ([], {}))

    def test_stored(self):
        def e(seen, rebind, old=True):
            return dict(monitor=.01, macro=dict(seen=dict(valid=seen), rebind=dict(valid=rebind)), pooled=dict(neutral_C=5.),
                        stored=dict(monitor=.01, macro=dict(seen=dict(valid=.95), rebind=dict(valid=.10)), pooled=dict(neutral_C=5.5)) if old else None)
        rows, flagged = er.stored({}, {("u", "end-a"): e(.95, .10), ("u", "end-b"): e(.955, .125), ("u", "scale"): e(.5, .5, False)})
        self.assertEqual([r[:2] for r in rows], [["u", "end-a"], ["u", "end-b"]])
        self.assertAlmostEqual(rows[1][3], 2.5)
        self.assertAlmostEqual(rows[0][4], -.5)
        self.assertEqual(flagged, [["u", "end-b"]])


if __name__ == "__main__":
    unittest.main()
