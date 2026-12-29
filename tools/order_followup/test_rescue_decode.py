"""Offline CPU tests for the free-running name interventions."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.order_followup import rescue_decode as rescue


def problem(kind):
    prompt = (f"Variables {kind}:\naaa = bbb.\nbbb = 2.\nccc = aaa.\nddd = 7.\n"
              "Question: What is the value of aaa?\nSolution:")
    return dict(id=kind, family_id="f", parent_id="p", prompt=prompt, answer=2,
                all_values=dict(aaa=2, bbb=2, ccc=2, ddd=7),
                gold_lines=[["bbb", "bbb = 2.", 2], ["aaa", "aaa = bbb = 2.", 2]])


class Tokenizer:
    """Unequal prompt lengths, whole and split names, one-token delimiter."""
    pad_token_id, eos_token_id = 0, 1
    pieces = ["_", "!", "early", "unknown", " aaa", " bbb", " ccc", " d", "dd",
              " z", "zz", " =", " 7.", " bad", " 2.", "\nAnswer: 2"]

    def __call__(self, texts, **kwargs):
        import torch
        from transformers import BatchEncoding
        ids = torch.tensor([[2, 3] if "unknown" in text else [0, 2] for text in texts])
        return BatchEncoding(dict(input_ids=ids, attention_mask=ids.ne(0).long()))

    def encode(self, text, **kwargs):
        ids = []
        while text:
            token = next(i for i, piece in enumerate(self.pieces) if text.startswith(piece))
            ids.append(token)
            text = text[len(self.pieces[token]):]
        return ids

    def decode(self, ids, **kwargs):
        return "".join(self.pieces[x] for x in ids)


class Script:
    """Read actual cache history and pick a different RHS after an edit."""
    device = "cpu"
    config = SimpleNamespace(max_position_embeddings=512)
    generation_config = SimpleNamespace(begin_suppress_tokens=[1])
    lm_head = staticmethod(lambda x: x)

    def eval(self):
        return self

    def generate(self, input_ids, **kwargs):
        import torch
        tok = Tokenizer()
        texts = [(" zzz" if row[-1] == 3 else " aaa") + " = bad = 2.\nAnswer: 2!"
                 for row in input_ids.tolist()]
        ids = [tok.encode(text) for text in texts]
        width = max(map(len, ids))
        return torch.tensor([row + tail + [0]*(width-len(tail))
                             for row, tail in zip(input_ids.tolist(), ids, strict=True)])

    def model(self, input_ids, attention_mask, position_ids, past_key_values, use_cache):
        import torch
        k = input_ids[:, None, :, None]
        history, _ = past_key_values.update(k, k, 0)
        history = history[:, 0, :, 0].tolist()
        assert len(history[0]) == attention_mask.size(1)
        pos = (attention_mask.cumsum(-1)-1).masked_fill(attention_mask == 0, 1)
        assert torch.equal(position_ids, pos[:, -input_ids.size(1):])
        logits = torch.full((*input_ids.shape, 16), -50.)
        for i, row in enumerate(history):
            for j in range(input_ids.size(1)):
                prefix = row[:len(row)-input_ids.size(1)+j+1]
                last = prefix[-1]
                scores = logits[i, j]
                if last in (2, 3):
                    scores[1] = 100  # suppressed only at the first step
                    scores[4], scores[6], scores[7], scores[5] = 8, 7, 6, 5
                    if last == 3:
                        scores[9] = 9
                elif last == 11:
                    # "bad =" is on the RHS and must always be free.
                    scores[{8: 12, 13: 14}.get(prefix[-2], 13)] = 10
                else:
                    scores[{7: 8, 9: 10, 12: 15, 14: 15, 15: 1}.get(last, 11)] = 10
        return SimpleNamespace(last_hidden_state=logits)


class RescueTests(unittest.TestCase):
    def test_modes_and_batched_rollback(self):
        rows = [problem("early"), problem("unknown")]
        cases = dict(greedy=["aaa", "zzz"], replay=["aaa", "zzz"],
                     name=["aaa", "aaa"], ready=["ddd", "zzz"],
                     combined=["ddd", "ddd"], sham=["ccc", "zzz"])
        self.assertEqual(set(cases), set(rescue.MODES))
        for mode, names in cases.items():
            with self.subTest(mode=mode):
                out = rescue.generate(Script(), Tokenizer(), rows, mode, batch=2)
                for i, (record, name) in enumerate(zip(out, names, strict=True)):
                    rhs = "7." if name == "ddd" else "bad = 2."
                    self.assertEqual(record["generated_text"], f" {name} = {rhs}\nAnswer: 2")
                    self.assertEqual(record["stop_reason"], "eos")
                    self.assertEqual(record["n_early"], 1-i)
                    self.assertEqual(record["n_unknown"], i)
                    self.assertEqual(record["n_interventions"], int(name != cases["greedy"][i]))
                    self.assertEqual(record["events"][0]["chosen"], name)
                if mode == "replay":
                    self.assertTrue(all(len(r["events"][0]["scores"]) == 4 for r in out))
                elif mode == "combined":
                    self.assertEqual(out[1]["events"][0]["name_choice"], "aaa")
                    self.assertEqual(out[1]["events"][0]["candidates"], ["bbb", "ddd"])

    def test_written_and_answer_boundary(self):
        prem = rescue.order.premises(problem("early")["prompt"])
        text = " ddd = 7. aaa ="
        event, written = rescue._proposal(prem, text, list(rescue.LHS.finditer(text))[-1])
        event["scores"] = dict(aaa=9., bbb=0., ccc=1., ddd=20.)
        self.assertEqual(written, {"ddd"})
        self.assertEqual(rescue._choose("ready", event, prem, written), "bbb")
        self.assertEqual(rescue._choose("sham", event, prem, written), "ccc")
        for text in (" bbb = 2. aaa =", "Answer: 1. aaa ="):
            match = list(rescue.LHS.finditer(text))[-1]
            self.assertIsNone(rescue._proposal(prem, text, match))
        cycle = dict(aaa="bbb", bbb="aaa")
        self.assertEqual(rescue._choose("ready", event, cycle, set()), "aaa")

    def test_forked_scores_equal_full_forwards(self):
        import torch
        from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM
        torch.manual_seed(123)
        cfg = LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=2, vocab_size=32,
                          max_position_embeddings=512, attn_implementation="eager")
        model = LlamaForCausalLM(cfg).eval()
        prompts = [[0, 0, 7, 16, 10], [4, 12, 5, 18, 8]]
        mask = torch.nn.functional.pad(torch.tensor(prompts).ne(0).long(), (0, 8), value=1)
        positions = (mask.cumsum(-1)-1).masked_fill(mask == 0, 1)
        cache = DynamicCache()
        tails = dict(aaa=[3, 9], ddd=[8, 16, 9])
        pending = [(0, prompts[0][:4], tails, {}), (1, prompts[1][:3], tails, {})]
        with torch.inference_mode():
            model.model(input_ids=torch.tensor(prompts), attention_mask=mask[:, :5],
                        position_ids=positions[:, :5], past_key_values=cache, use_cache=True)
            rescue._score(model, cache, mask, positions, pending, batch=3)
            self.assertEqual(cache.get_seq_length(), 5)
            for _, head, options, scores in pending:
                for name, ids in options.items():
                    seq = torch.tensor([[x for x in head if x] + ids])
                    logits = model(input_ids=seq, use_cache=False).logits[0, -len(ids)-1:-1]
                    want = sum(logits.log_softmax(-1)[j, x].item() for j, x in enumerate(ids))
                    self.assertAlmostEqual(scores[name], want, places=5)

    def test_llama_replay_matches_native_generate(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        cfg = LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=2, vocab_size=16,
                          max_position_embeddings=512, attn_implementation="eager",
                          begin_suppress_tokens=[1], eos_token_id=1, pad_token_id=0)
        model = LlamaForCausalLM(cfg).eval()
        # A deterministic bigram Llama. Both rows trigger a real cache crop.
        with torch.no_grad():
            for param in model.parameters():
                if param.ndim == 2:
                    param.zero_()
            model.model.embed_tokens.weight.copy_(torch.eye(16))
            head = model.lm_head.weight
            for prev, nxt in {2: 4, 3: 9, 9: 10, 10: 11, 4: 11, 11: 12, 12: 15, 15: 1}.items():
                head[nxt, prev] = 1
            head[1, 2:4] = 2
        rows = [problem("early"), problem("unknown")]
        greedy, replay = [rescue.generate(model, Tokenizer(), rows, mode) for mode in ("greedy", "replay")]
        for native, noop in zip(greedy, replay, strict=True):
            self.assertEqual(native["generated_text"], noop["generated_text"])
            self.assertEqual(native["stop_reason"], noop["stop_reason"])
            self.assertEqual(len(noop["events"]), 1)
            self.assertIn("scores", noop["events"][0])


if __name__ == "__main__":
    unittest.main()
