import unittest

if __package__:
    from . import order
else:
    import order

ROW = {
    "prompt": ("Variables (arithmetic modulo 23):\npup = 3.\nfot = pup - bok.\ntep = fot + 19.\n"
               "dim = tev + 17.\nbok = 3.\ntev = fot + 13.\nQuestion: What is the value of tep?\nSolution:"),
    "all_values": {"pup": 3, "bok": 3, "fot": 0, "tep": 19, "tev": 13, "dim": 7},
    "gold_lines": [["pup", "pup = 3.", 3], ["bok", "bok = 3.", 3], ["fot", "fot = pup - bok = 3 - 3 = 0.", 0],
                   ["tep", "tep = fot + 19 = 0 + 19 = 19.", 19]],
}
GOLD = " pup = 3. bok = 3. fot = pup - bok = 3 - 3 = 0. tep = fot + 19 = 0 + 19 = 19.\nAnswer: 19"


def labels(text):
    return [(s, t) for _, s, t in order.walk(ROW, text)["lines"]]


class OrderTests(unittest.TestCase):
    def test_reference_solution(self):
        w = order.walk(ROW, GOLD)
        self.assertEqual(labels(GOLD), [("ready", True)] * 4)
        self.assertTrue(w["dep"] and w["gold"])
        self.assertEqual((len(w["risk"]), w["first"]), (4, None))

    def test_given_constants_in_either_order(self):
        w = order.walk(ROW, GOLD.replace(" pup = 3. bok = 3.", " bok = 3. pup = 3."))
        self.assertTrue(w["dep"])
        self.assertFalse(w["gold"])
        self.assertIsNone(w["first"])

    def test_skipped_line_is_early_and_can_be_true(self):
        text = " pup = 3. fot = pup - bok = 3 - 3 = 0. tep = fot + 19 = 0 + 19 = 19.\nAnswer: 19"
        w = order.walk(ROW, text)
        self.assertEqual(labels(text), [("ready", True), ("early", True), ("ready", True)])
        self.assertFalse(w["dep"])
        self.assertIsNone(w["first"])

    def test_early_false_line_on_and_off_the_path(self):
        on = order.walk(ROW, " pup = 3. tep = fot + 19 = 3 + 19 = 22.\nAnswer: 22")
        self.assertEqual((on["first"], on["first_index"], on["on_path"]), ("early", 1, True))
        self.assertEqual(on["risk"], [("ready", True), ("early", False)])
        off = order.walk(ROW, " pup = 3. bok = 3. tev = pup - bok = 3 - 3 = 0.\nAnswer: 0")
        self.assertEqual((off["first"], off["on_path"]), ("early", False))

    def test_false_ready_line_keeps_the_order(self):
        text = " pup = 3. bok = 3. fot = pup - bok = 3 - 3 = 5. tep = fot + 19 = 5 + 19 = 1.\nAnswer: 1"
        w = order.walk(ROW, text)
        self.assertEqual(labels(text), [("ready", True), ("ready", True), ("ready", False), ("ready", False)])
        self.assertTrue(w["dep"])
        self.assertEqual((w["first"], w["first_index"], len(w["risk"])), ("ready", 2, 3))

    def test_wrong_operand_value_and_unknown_name(self):
        text = " pup = 3. bok = 3. fot = pup - bok = 3 - 4 = 0. zzz = 1.\nAnswer: 0"
        self.assertEqual(labels(text)[2:], [("ready", False), ("unknown", False)])
        self.assertFalse(order.walk(ROW, text)["dep"])
        w = order.walk(ROW, " zzz = 1.\nAnswer: 1")
        self.assertEqual((w["first"], w["on_path"]), ("unknown", None))

    def test_tally_rates_and_split(self):
        texts = [GOLD, " pup = 3. tep = fot + 19 = 3 + 19 = 22.\nAnswer: 22",
                 " pup = 3. bok = 3. fot = pup - bok = 3 - 3 = 5.\nAnswer: 5"]
        walks = [order.walk(ROW, t) for t in texts]
        a = order.tally(walks, [True, False, False])
        self.assertEqual((a["n"], a["valid"], a["dep"], a["valid_dep"]), (3, 1, 2, 1))
        self.assertEqual((a["risk_ready"], a["risk_ready_false"], a["risk_early"], a["risk_early_false"]), (8, 1, 1, 1))
        self.assertEqual((a["first_ready"], a["first_early"], a["first_early_on_path"]), (1, 1, 1))
        r = order.rates(a)
        self.assertAlmostEqual(r["line_not_ready"], 100 / 9)
        self.assertAlmostEqual(r["ready_line_false"], 100 / 8)
        self.assertAlmostEqual(r["valid_in_order"], 50.0)
        self.assertAlmostEqual(r["valid_out_of_order"], 0.0)
        b = order.tally(walks[:2], [True, False])
        s = order.split_gap(a, b)
        self.assertAlmostEqual(s["gap"], s["share"] + s["inside"] + s["outside"], places=9)
        self.assertAlmostEqual(s["gap"], 100 * (1 / 2 - 1 / 3), places=9)
        self.assertIsNone(order.rates(order.tally([], []))["valid"])


if __name__ == "__main__":
    unittest.main()
