"""Synthetic checks of the immediate post-prefix event."""
import unittest
from tools.order_followup import mirror, mirror_native, order, test_mirror


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.site = next(mirror._sites(test_mirror.fixture(), str.encode))
        cls.row = cls.site["texts"]["x"]
        pos = cls.site["positions"]["target"][0]
        cls.prefix = mirror._forced(cls.row,pos)
        cls.lure = cls.row["names"][cls.site["t"]]

    def read(self,text):
        logp = [-2.0]*len(self.row["names"])
        logp[self.site["t"]] = -0.5
        metrics = dict(valid=100.*order.valid(self.row,text),lure_log_odds=1.5,lure_top=100.)
        return mirror_native.measure(self.site,"x","target",dict(generated_text=text,logp=logp,metrics=metrics))

    def test_correct_later_lure_not_counted(self):
        x = self.read(self.row["target"])
        self.assertEqual((x["next_ref"],x["next_lure"],x["lure_top"]),(100.,0.,100.))
        self.assertEqual(x["logp_lure"]-x["logp_ref"],x["lure_log_odds"])

    def test_initial_wrong_equation(self):
        x = self.read(self.prefix+" "+self.lure+" = 999999.")
        self.assertEqual((x["next_lure"],x["lure_first_error"],x["lure_and_invalid"]),(100.,100.,100.))

    def test_incomplete_or_missing(self):
        x = self.read(self.prefix+" "+self.lure+" =")
        self.assertEqual((x["next_lure"],x["lure_first_error"]),(100.,0.))
        x = self.read(self.prefix+" Answer: 0")
        self.assertEqual((x["unparsed"],x["next_lure"]),(100.,0.))
        with self.assertRaises(ValueError):
            self.read("")

if __name__ == "__main__":
    unittest.main()
