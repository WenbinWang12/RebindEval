"""Synthetic no-network checks of a single complete-LHS intervention."""
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from tools.order_followup import target_decode as td


def problem(i):
    prompt = (f"Variables {i}:\nbbb = 2.\nddd = bbb.\naaa = ddd.\naab = aaa.\n"
              "Question: What is the value of ddd?\nSolution:")
    return dict(id=str(i),family_id="f",parent_id="p",word="x",background=1,
                names=["aaa","aab","bbb","ddd"], t=0, u=1, pos=1, due=3, s=2,
                prompt=prompt, prefix=prompt+" bbb = 2.", answer=2,
                all_values=dict(aaa=2,aab=2,bbb=2,ddd=2),
                gold_lines=[["bbb","bbb = 2.",2],["ddd","ddd = bbb = 2.",2]])


class Tokenizer:
    pad_token_id, eos_token_id = 0, 1
    pieces = ["_", "!", " aa", "a", "b", " ddd", " bbb", " =", " 2.", " 9.",
              "\nAnswer: 2", "\nAnswer: 9", "=", " ", "x", "y"]

    def encode(self, text, **kwargs):
        p = text.split("Variables ")[1][0]
        prefix = problem(p)["prefix"]
        tokens = [16+int(p)]
        text = text[len(prefix):]
        while text:
            token = next(i for i,x in enumerate(self.pieces) if text.startswith(x))
            tokens.append(token)
            text = text[len(self.pieces[token]):]
        return tokens

    def __call__(self, texts, **kw):
        import torch
        from transformers import BatchEncoding
        ids = torch.tensor([self.encode(t) for t in texts])
        return BatchEncoding(dict(input_ids=ids, attention_mask=ids.ne(0).long()))

    def decode(self, ids, **kw):
        return "".join(self.pieces[i] for i in ids)


class Script:
    device = "cpu"
    config = SimpleNamespace(max_position_embeddings=512)

    def __init__(self, drift=False):
        self.drift, self.hooks = drift, []

    def eval(self):
        return self

    def generate(self, input_ids, logits_processor=None, **kwargs):
        import torch
        assert kwargs["max_new_tokens"] == 256 and not kwargs["do_sample"]
        if logits_processor:
            self.hooks.append(len(input_ids))
        n = input_ids.size(1)
        seq = input_ids
        for step in range(16):
            scores = torch.full((len(seq),32),-50.)
            for k,row in enumerate(seq.tolist()):
                native = row[0] - 16
                if self.drift and len(seq)==2 and logits_processor:
                    native = 2
                ids = row[n:]
                if not ids:
                    token = [2,2,5,2,10][native]
                elif ids==[2]:
                    token = 4 if native==1 else 3
                elif ids[-1] in (3,4,5):
                    token = 12 if native==3 else 7
                elif ids[-1] in (12,7):
                    token = 8 if ids[0]==5 else 9
                elif ids[-1] in (8,9):
                    token = 10 if ids[-1]==8 else 11
                else:
                    token = 1
                scores[k,token] = 1.
            for proc in logits_processor or []:
                scores = proc(seq,scores)
            nxt = scores.argmax(-1,keepdim=True)
            seq = torch.cat([seq,nxt],dim=1)
            if nxt.eq(1).all():
                break
        return seq


def scores(model,tok,rows,batch):
    # Already-written bbb is strongest. For id=0 the best allowed choice
    # is an unready name. For id=1 a tie should follow displayed order.
    return [dict(id=r["id"],logp=[-2.,-1.,-.1,-2.],lengths=[3,3,2,2]) for r in rows]


class TargetTests(TestCase):
    @patch.object(td.infer,"continuations",scores)
    def test_arms_and_replay(self):
        for drift in (False,True):
            model = Script(drift)
            out = td.evaluate(model,Tokenizer(),[problem(i) for i in range(5)],batch=5)
            self.assertEqual([x["trigger"] for x in out],["targeted","placebo",None,None,None])
            self.assertEqual([x["replacement"] for x in out],["aab","ddd",None,None,None])
            self.assertEqual(out[0]["candidates"],["ddd","aab"])
            self.assertEqual(out[0]["targeted"]["generated_text"]," bbb = 2. aab = 9.\nAnswer: 9")
            self.assertEqual(out[1]["placebo"]["generated_text"]," bbb = 2. ddd = 2.\nAnswer: 2")
            self.assertFalse(out[1]["baseline"]["valid"])
            self.assertTrue(out[1]["placebo"]["valid"])
            self.assertTrue(out[1]["placebo"]["answer"])
            self.assertEqual(model.hooks,[2,2,5,5] if drift else [2,2])
            for i, row in enumerate(out):
                self.assertEqual(row["replay_checked"],i<2)
                self.assertEqual(row["replay_fallback"],i<2 and drift)
                self.assertEqual(row["hit_t"],i==0)
                self.assertEqual(row["hit_u"],i==1)
                for arm in ("targeted","placebo"):
                    if row["trigger"] != arm:
                        self.assertEqual(row["baseline"],row[arm])

    def test_validation(self):
        for changes in (dict(t=1),dict(t=2),dict(u=9),dict(prefix="bad"),dict(pos=0)):
            with self.assertRaises(ValueError):
                td._check(dict(problem(0),**changes))

    def test_real_hf_hook_and_variable_lengths(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(420)
        cfg = LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=2, vocab_size=32,
                          max_position_embeddings=512, attn_implementation="eager")
        model = LlamaForCausalLM(cfg).eval()
        ids = torch.tensor([[0,2,5],[6,2,8]])
        opts = dict(input_ids=ids, attention_mask=ids.ne(0).long(), max_new_tokens=6,
                    do_sample=False, num_beams=1, use_cache=True, pad_token_id=0, eos_token_id=1)
        ref = model.generate(**opts)
        self.assertTrue(torch.equal(ref,td._Override(model,[[],[]]).generate(**opts)))
        result = td._Override(model,[[2,3,7],[5,7]]).generate(**opts)
        self.assertEqual(result[0,3:6].tolist(),[2,3,7])
        self.assertEqual(result[1,3:5].tolist(),[5,7])


if __name__=="__main__":
    main()
