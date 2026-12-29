"""CPU checks of the first-false-line classes and of their reading with the registered contrasts."""
import unittest

import numpy as np

from tools.order_followup import ch_followup as fu, ch_forms as forms, ch_forms_report as fr, ch_transfer, order
from tools.order_followup import ch_dataswitch_report as dr, ch_scales_report as sr, ch_spectral_report as pr
from tools.order_followup import test_ch_followup as base

PROMPT = """Variables (arithmetic modulo 23):
mol = nir + 12.
nir = rat.
lor = rat + rut.
tol = 21.
rat = zop - rut.
rut = 15.
rad = zop + tol.
zop = 13.
Question: What is the value of lor?
Solution:"""
TARGET = " zop = 13. rut = 15. rat = zop - rut = 13 - 15 = 21. lor = rat + rut = 21 + 15 = 13.\nAnswer: 13"
COPY = """Variables (arithmetic modulo 23):
aaa = 5.
bbb = aaa.
ccc = bbb + 3.
Question: What is the value of ccc?
Solution:"""
COPY_TARGET = " aaa = 5. bbb = aaa = 5. ccc = bbb + 3 = 5 + 3 = 8.\nAnswer: 8"
# Outputs for PROMPT by the class they must get.
CASES = {
    "valid": [
        TARGET,
        # Another legal order, a given off the path and a copy line.
        " rut = 15. tol = 21. zop = 13. rat = zop - rut = 13 - 15 = 21. nir = rat = 21. lor = rat + rut = 21 + 15 = 13.\nAnswer: 13",
        # Lines left out and the value carried: true, so valid.
        " lor = rat + rut = 21 + 15 = 13.\nAnswer: 13",
        # A computed variable as a bare number is true when the number is its value.
        " zop = 13. rut = 15. rat = 21. lor = rat + rut = 21 + 15 = 13.\nAnswer: 13",
    ],
    "no_false_line": [" zop = 13. rut = 15.\nAnswer: 12", " zop = 13. rut = 15. rat = zop - rut = 13 - 15 = 21."],
    "outside": [" zop = 13. xyz = 4. rut = 15.\nAnswer: 13"],
    "given_line": [" zop = 12. rut = 15.\nAnswer: 13", " rut = zop + tol = 13 + 21 = 11.\nAnswer: 13"],
    "as_given": [" zop = 13. rut = 15. rat = 13. lor = rat + rut = 13 + 15 = 5.\nAnswer: 5", " rat = 15.\nAnswer: 13"],
    "other_line": [" zop = 13. rut = 15. rat = zop + rut = 13 + 15 = 5.\nAnswer: 13", " zop = 13. rad = zop = 13.\nAnswer: 13"],
    "garbled": [
        " zop = 13. rut = 15. rat = zop - rut = 20.\nAnswer: 13",
        " zop = 13. rut = 15. rat = zop - rut = 13 - = 21.\nAnswer: 13",
        " zop = 13. mol = nir + 12 = 21 + 11 = 9.\nAnswer: 13",
        " zop = 13. rut = 15. rat = zop - rut = 13 - 15 = x.\nAnswer: 13",
    ],
    "given_misread": [
        " zop = 13. rut = 15. rat = zop - rut = 13 - 21 = 15.\nAnswer: 13",
        # The first wrong number decides, and a given need not have been copied.
        " rat = zop - rut = 15 - 13 = 2.\nAnswer: 13",
    ],
    "written_misread": [" zop = 13. rut = 15. rat = zop - rut = 13 - 15 = 21. lor = rat + rut = 20 + 15 = 12.\nAnswer: 12"],
    "premature": [
        " zop = 13. rut = 15. lor = rat + rut = 13 + 15 = 5.\nAnswer: 5",
        " zop = 13. nir = rat = 13.\nAnswer: 13",
        " mol = nir + 12 = 13 + 12 = 2.\nAnswer: 13",
    ],
    "arithmetic": [
        " zop = 13. rut = 15. rat = zop - rut = 13 - 15 = 20.\nAnswer: 13",
        " zop = 13. rut = 15. rat = zop - rut = 13 - 15 = 21. nir = rat = 21 = 20.\nAnswer: 13",
    ],
}


def record(text, prompt=PROMPT, target=TARGET, **extra):
    """A prediction row as ch_transfer.evaluate stores it, with labels computed from the text."""
    prem = order.premises(prompt)
    answer = int(order.ANSWER.search(target).group(1))
    ref = dict(prompt=prompt, all_values=forms.values(prem, 23), gold_lines=order.produced(target), answer=answer)
    walk, valid = order.walk(ref, text), order.valid(ref, text)
    m = order.ANSWER.search(text)
    return dict(id="row", prompt=prompt, target=target, generated_text=text, gold_answer=answer, valid=valid,
                first=walk["first"], first_index=walk["first_index"], answer=bool(m) and int(m.group(1)) == answer,
                early_false=walk["first"] == "early", ready_false=walk["first"] == "ready",
                unknown_false=walk["first"] == "unknown", no_false_invalid=walk["first"] is None and not valid, **extra)


def packet(shift=0):
    """512 paired rows in 16 families. Rebind outputs cycle through CASES, Seen outputs are the reference."""
    texts = [t for group in CASES.values() for t in group]
    rows = []
    for f in range(16):
        for p in range(16):
            common = dict(family_id=f"vt{f:02d}", parent_id=f"vt{f:02d}/{p}")
            rows.append(dict(record(TARGET, **common), id=f"{f}/{p}/seen", arm="seen"))
            rows.append(dict(record(texts[(f * 5 + p + shift) % len(texts)], **common), id=f"{f}/{p}/rebind", arm="rebind"))
    grid = {f"vt{f:02d}": {k: float(f + i) for i, k in enumerate(fu.GRID)} for f in range(16)}
    return dict(grid=dict(by_family=grid), transfer=dict(predictions=rows, macro=ch_transfer.summarize(rows)))


def widen(table):
    """A synthetic registered table with every class column set to the mirror image of Rebind."""
    return np.concatenate([table, np.repeat(100 - table[:, [fu.KEYS.index("Rebind")]], len(forms.KEYS), axis=1)], axis=1)


class Classes(unittest.TestCase):
    def test_every_class(self):
        self.assertEqual(set(CASES), set(forms.FORMS))
        for name, texts in CASES.items():
            for text in texts:
                with self.subTest(form=name, text=text):
                    self.assertEqual(forms.classify(record(text)), name)

    def test_copy_of_a_given(self):
        for text, name in ((COPY_TARGET, "valid"), (" aaa = 5. bbb = aaa = 4.\nAnswer: 8", "given_misread"),
                           (" bbb = aaa = 5. ccc = bbb + 3 = 5 + 3 = 8.\nAnswer: 8", "valid"),
                           (" bbb = 4. ccc = bbb + 3 = 4 + 3 = 7.\nAnswer: 7", "as_given"),
                           (" aaa = 5. ccc = bbb + 3 = 4 + 3 = 7.\nAnswer: 7", "premature")):
            self.assertEqual(forms.classify(record(text, COPY, COPY_TARGET)), name)

    def test_values(self):
        got = forms.values(order.premises(PROMPT), 23)
        self.assertEqual(got, dict(zop=13, rut=15, tol=21, rat=21, nir=21, lor=13, mol=10, rad=11))
        for bad in ({"aaa": "bbb", "bbb": "aaa"}, {"aaa": "bbb * 2", "bbb": "1"}, {"aaa": "1 + 2 + 3"}):
            with self.assertRaises(ValueError):
                forms.values(bad, 23)

    def test_refuses_rows_that_do_not_follow_from_their_text(self):
        row = record(CASES["premature"][0])
        for change in (dict(first_index=0), dict(valid=True), dict(first="ready"),
                       dict(target=TARGET.replace("21 + 15 = 13", "21 + 15 = 12"))):
            with self.assertRaises(ValueError):
                forms.classify({**row, **change})

    def test_table(self):
        p = packet()
        t = forms.table(p)
        self.assertEqual(t.shape, (16, len(forms.KEYS)))
        self.assertTrue(np.allclose(t[:, :len(forms.FORMS)].sum(1), 100))
        col = {k: t[:, i] for i, k in enumerate(forms.KEYS)}
        self.assertTrue(np.allclose(col["false_line"], 100 - col["valid"] - col["no_false_line"]))
        self.assertTrue(np.allclose(col["operand_number"], col["given_misread"] + col["written_misread"] + col["premature"]))
        self.assertTrue(np.allclose(col["own_definition"], col["operand_number"] + col["garbled"] + col["arithmetic"]))
        # Family 0 holds the first 16 texts of CASES in order.
        texts = [(k, x) for k, group in CASES.items() for x in group]
        want = [100 * sum(k == name for k, _ in texts[:16]) / 16 for name in forms.FORMS]
        self.assertTrue(np.allclose(t[0, :len(forms.FORMS)], want))
        self.assertGreater(len({tuple(r) for r in t.tolist()}), 4)
        p["transfer"]["macro"]["rebind"]["valid"] += .01
        with self.assertRaises(ValueError):
            forms.table(p)
        short = packet()
        short["transfer"]["predictions"] = short["transfer"]["predictions"][:-2]
        with self.assertRaises(ValueError):
            forms.table(short)


class Reading(unittest.TestCase):
    def test_extended_tables_keep_the_registered_columns(self):
        p, q = packet(), packet(3)
        keys, fn = fu.KEYS, fu.family_table
        plain, signature = fu.family_table(p)
        with fr.extended():
            self.assertEqual(fu.KEYS, fr.ALL)
            wide, again = fu.family_table(p, signature)
            other, _ = fu.family_table(q, signature)
        self.assertEqual((fu.KEYS, fu.family_table), (keys, fn))
        self.assertEqual(again, signature)
        self.assertEqual(wide.shape, (16, len(fu.KEYS) + len(forms.KEYS)))
        self.assertTrue(np.array_equal(wide[:, :len(fu.KEYS)], plain))
        self.assertTrue(np.array_equal(wide[:, len(fu.KEYS):], forms.table(p)))
        self.assertTrue(np.allclose(wide[:, fr.ALL.index("valid")], wide[:, fr.ALL.index("Rebind")]))
        self.assertFalse(np.array_equal(other, wide))
        with self.assertRaises(RuntimeError):
            with fr.extended():
                raise RuntimeError("stop")
        self.assertEqual((fu.KEYS, fu.family_table), (keys, fn))
        self.assertEqual(fr.ALL[:len(keys)], keys)

    def test_scales(self):
        data = {k: (widen(t), loss) for k, (t, loss) in base.Scales.tables(None, first=-5., am_ma=-1.).items()}
        with fr.extended():
            orders, means, diffs = sr.contrasts(data)
            registered = sr.read_predictions(diffs)
        self.assertEqual(len(means[0]), 3 + len(fr.ALL))
        got = fr.predicted(fr.read(diffs["first_682"], forms.PRIMARY), +1)
        # The class column mirrors Rebind, so the first-half effect has the opposite sign and the same size.
        self.assertAlmostEqual(got["mean"], -registered["P2"]["mean"])
        self.assertAlmostEqual(got["lo95"], -registered["P2"]["hi95"])
        self.assertEqual((got["verdict"], registered["P2"]["verdict"]), (fu.VERDICTS[0], fu.VERDICTS[0]))
        self.assertEqual(len(got["by_order"]), 4)
        self.assertEqual(fr.predicted(fr.read(diffs["first_682"], forms.PRIMARY), -1)["verdict"], fu.VERDICTS[3])

    def test_switch_rule_is_the_registered_rule_on_the_mirrored_measure(self):
        words = {"repaired": "repaired", "locked in": "locked in", "partly repaired": "partly repaired",
                 "undetermined": "undetermined",
                 "not readable, the reassigned text did not move this set":
                     "not readable, the reassigned text did not lower this share in this set",
                 "no first-half deficit to repair in this set": "no first-half excess to remove in this set"}
        seen = set()
        for repaired in (True, False):
            data = {k: (widen(t), w) for k, (t, w) in base.DataSwitch.tables(None, repaired).items()}
            with fr.extended():
                orders, means, diffs, index = dr.analyze(data, base.FAMILIES, base.TREATED)
                registered = dr.verdicts(diffs, index)
            for group in ("treated", "untreated"):
                r = {name: fr.read(diffs[c][:, index[group]], forms.PRIMARY)
                     for name, c in (("data", "data_682"), ("base", "first|orig_682"), ("after", "first|div_682"),
                                     ("repair", "repair_682"))}
                word = fr.switch_rule(r["data"], r["base"], r["after"], r["repair"])
                self.assertEqual(word, words[registered[group]["measures"]["Rebind"]["verdict"]])
                self.assertAlmostEqual(r["repair"]["mean"], -registered[group]["measures"]["Rebind"]["repair"]["mean"])
                seen.add(word)
        self.assertEqual(len(seen), 3)

    def test_switch_rule_branches(self):
        def r(lo, hi):
            return dict(mean=(lo + hi) / 2, lo95=lo, hi95=hi)
        down, up, zero = r(-3, -1), r(1, 3), r(-1, 1)
        self.assertTrue(fr.switch_rule(zero, up, up, down).startswith("not readable"))
        self.assertTrue(fr.switch_rule(up, up, up, down).startswith("not readable"))
        self.assertTrue(fr.switch_rule(down, zero, zero, down).startswith("no first-half excess"))
        self.assertEqual(fr.switch_rule(down, up, zero, down), "repaired")
        self.assertEqual(fr.switch_rule(down, up, down, down), "repaired")
        self.assertEqual(fr.switch_rule(down, up, up, down), "partly repaired")
        self.assertEqual(fr.switch_rule(down, up, up, zero), "locked in")
        self.assertEqual(fr.switch_rule(down, up, up, up), "locked in")
        self.assertEqual(fr.switch_rule(down, up, zero, zero), "undetermined")

    def test_spectral_rule_is_the_registered_rule_on_the_mirrored_measure(self):
        seen = set()
        for offset, slope in ((dict(p1=4., p05=2.), .05), (dict(p1=-.3, p05=-.2), -3.), (dict(p1=4., p05=2.), -3.),
                              (dict(p1=-.3, p05=-.2), .05)):
            records = base.Spectral.records(base.Spectral, offset, slope)
            for r in records.values():
                r["nodes"] = {n: (widen(t), loss, moved) for n, (t, loss, moved) in r["nodes"].items()}
            with fr.extended():
                diffs = pr.analyze(records, 682)[5]
                registered = pr.verdict(diffs)["Rebind"]
                shape, middle, size = (pr.read(diffs, c, forms.PRIMARY) for c in
                                       ("at_adamw:p1-muon", "at_adamw:p05-muon", "slope:mean of muon, p05, p1"))
                native = pr.read(diffs, "final:muon@0.001-adamw", forms.PRIMARY)
            self.assertEqual(fr.spectral_rule(shape, middle, size), registered["verdict"])
            self.assertAlmostEqual(shape["mean"], -registered["shape"]["mean"])
            self.assertAlmostEqual(size["hi95"], -registered["size"]["lo95"])
            self.assertIsNotNone(native)
            seen.add(registered["verdict"])
        self.assertEqual(len(seen), 4)
        self.assertEqual(fr.spectral_rule(None, None, None), "not readable yet")
        down, up = dict(mean=-2., lo95=-3., hi95=-1.), dict(mean=2., lo95=1., hi95=3.)
        self.assertEqual(fr.spectral_rule(down, None, up), "spectral shape and step size both matter")
        # The middle arm must lie between the flat spectrum and the kept one, or be below zero itself.
        self.assertEqual(fr.spectral_rule(down, dict(mean=1., lo95=-1., hi95=3.), up), "step size")
        self.assertEqual(fr.spectral_rule(down, dict(mean=-4., lo95=-5., hi95=-3.), down), "spectral shape")


if __name__ == "__main__":
    unittest.main()
