import unittest

if __package__:
    from .igsm import graph, classify, explicit_premises
    from .igsm_archive import event_counts, EVENTS
else:
    from igsm import graph, classify, explicit_premises
    from igsm_archive import event_counts, EVENTS

X = "Define Team's Pens as a; so a = 18."
Y = "Define Team's Books as b; so b = 7."
Z = "Define Team's Items as c; so c = a + b = 18 + 7 = 2."
G = graph(" ".join([X, Y, Z]))


class IGSMTests(unittest.TestCase):
    def test_parallel_order_and_letter_renaming(self):
        text = ("Define Team's Books as a; so a = 7. Define Team's Pens as b; so b = 18. "
                "Define Team's Items as c; so c = a + b = 7 + 18 = 2.\nAnswer: 2")
        self.assertEqual(classify(G, text), (True, False, None))

    def test_early_before_content(self):
        self.assertEqual(classify(G, f"{Z} {X} {Y}"), (False, False, "early"))
        self.assertEqual(classify(G, f"{X} {Y} {Z}".replace("18 +", "17 +")), (True, True, "content"))

    def test_intermediate_alias(self):
        z = "Define Team's Points as c; d = a - b = 18 - 7 = 11; so c = 3 * d = 3 * 11 = 10."
        target = f"{X} {Y} {z}"
        r = graph(target)
        self.assertEqual(classify(r, target), (True, True, None))
        self.assertEqual(classify(r, f"{X} {z} {Y}"), (False, False, "early"))
        self.assertEqual(classify(r, f"{X} {Y} {z}".replace("a - b", "b - a"))[2], "content")

    def test_absent_and_extra_entities(self):
        self.assertEqual(classify(G, "")[2], "incomplete")
        self.assertEqual(classify(G, X + " " + X)[2], "repeat")
        problem = "The number of each Family's Books equals 7. What is the answer?"
        self.assertEqual(classify(G, Y.replace("Team", "Family"), explicit_premises(problem))[2],
                         "outside_premise")
        self.assertEqual(classify(G, Y.replace("Team", "Family"))[2], "outside_other")
        self.assertEqual(classify(G, "junk")[2], "unparsed")

    def test_official_results_are_separate(self):
        for issue in (*EVENTS[:-1], None):
            for official in (False, True):
                tally = event_counts(official, False, False, issue)
                self.assertEqual(sum(tally[-len(EVENTS):]), int(not official))
                self.assertEqual(tally[0], official)


if __name__ == "__main__":
    unittest.main()
