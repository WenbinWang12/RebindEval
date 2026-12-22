"""Check answer extraction and, where installed, offline CPU sampling."""
from importlib.util import find_spec
import unittest

if __package__:
    from . import transfer_eval as ev
else:
    import transfer_eval as ev


class AnswerTests(unittest.TestCase):
    def test_decimal_normalization(self):
        for raw, expected in ((" +001.50 ", "1.5"), ("-0.00", "0"), ("-1,200.0010", "-1200.001"),
                              ("1,23", None), ("1/2", None), ("2e3", None), ("NaN", None)):
            with self.subTest(raw=raw):
                self.assertEqual(ev.numeric(raw), expected)

    def test_primary_strict_and_loose(self):
        cases = [
            ("", None, None, None),
            ("No numerical answer", None, None, None),
            ("#### 400\n#### -1,500.00\n", "-1500", "-1500", "-1500"),
            ("The final answer is: $2,300.40!", "2300.4", None, "2300.4"),
            ("Answer = 003.01", "3.01", None, "3.01"),
            ("8 - 8 = 0\n#### 0.", "0", None, "0"),
            (r"\boxed{ -3.0 }", "-3", None, "-3"),
            ("We get 4.\n+005.00", "5", None, "5"),
            ("There are 17 apples left.", None, None, "17"),
            ("#### 4\nThen 1 more", None, None, "1"),
        ]
        for text, primary, strict, loose in cases:
            with self.subTest(text=text):
                self.assertEqual(ev.answers(text), dict(prediction=primary, strict=strict, loose=loose))

    def test_stop_before_next_problem(self):
        for marker in ("Question:", "  problem 2:", "Q3:"):
            text = f"#### 9\n{marker} What is 2 + 1?\n#### 3"
            with self.subTest(marker=marker):
                self.assertEqual(ev.answers(text), dict(prediction="9", strict="9", loose="9"))
        self.assertEqual(ev.answers("Question: retry\n#### 1")["loose"], None)

    def test_resume_verifies_order_and_scores(self):
        rows = [dict(gold="2"), dict(gold="5")]
        records = [dict(id=i, draw=j, gold=rows[i]["gold"], text="#### 2", **ev.answers("#### 2"))
                   for i in (1, 0) for j in (0, 1)]
        self.assertEqual(ev.part_rows(records, [1, 0], rows, 2), 4)
        for bad in (records[::-1], records[:-1], [dict(records[0], prediction="5"), *records[1:]],
                    [dict(records[0], gold="2"), *records[1:]]):
            with self.assertRaises(ValueError):
                ev.part_rows(bad, [1, 0], rows, 2)


class Tokenizer:
    eos_token_id = 2
    pad_token_id = None

    @staticmethod
    def batch_decode(rows, **kwargs):
        return [" ".join(map(str, ids)) for ids in rows]


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "Requires torch and transformers")
class SamplingTests(unittest.TestCase):
    def test_offline_cpu_models(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM, SmolLM3Config, SmolLM3ForCausalLM

        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        inputs = [[60, 61, 62], [63]]
        # Suppress the prompt vocabulary and EOS so any prefix or padding
        # accidentally included in decoding is distinguishable from samples.
        forbidden = [2, 60, 61, 62, 63]
        params = dict(ev.SETTINGS, max_new_tokens=8, suppress_tokens=forbidden)
        for config, model_cls in ((LlamaConfig, LlamaForCausalLM), (SmolLM3Config, SmolLM3ForCausalLM)):
            with self.subTest(model=model_cls.__name__), torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                cfg = config(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             head_dim=8, max_position_embeddings=64, bos_token_id=1, eos_token_id=2,
                             pad_token_id=0)
                model = model_cls(cfg).cpu().eval()
                tok = Tokenizer()
                first = ev.generate(model, tok, inputs, 4, 42, params)
                self.assertEqual(first, ev.generate(model, tok, inputs, 4, 42, params))
                self.assertNotEqual(first, ev.generate(model, tok, inputs, 4, 43, params))
                self.assertEqual(len(first), 8)
                for start in (0, 4):
                    self.assertGreater(len({s["text"] for s in first[start:start + 4]}), 1)
                for sample in first:
                    self.assertEqual(sample["generated_tokens"], 8)
                    self.assertTrue(sample["truncated"])
                    ids = list(map(int, sample["text"].split()))
                    self.assertEqual(len(ids), 8)
                    self.assertTrue(set(ids).isdisjoint(forbidden))
                # A forced first EOS yields empty decoded text on both rows.
                stop = dict(ev.SETTINGS, max_new_tokens=1, forced_eos_token_id=tok.eos_token_id)
                ended = ev.generate(model, tok, inputs, 1, 42, stop)
                self.assertEqual(ended, [dict(text="", generated_tokens=0, truncated=False,
                                              **ev.answers(""))] * 2)
                with self.assertRaises(ValueError):
                    ev.generate(model, tok, inputs, 1, 42, dict(params, max_new_tokens=64))


if __name__ == "__main__":
    unittest.main()
