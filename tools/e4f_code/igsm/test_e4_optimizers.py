"""CPU tests for the E4a trainer: the 'all' path equals the E1 trainer; component splits are exact."""
import ast
import importlib.util
from pathlib import Path
import sys
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

HERE = Path(__file__).resolve().parent
E1 = Path("/home/wenbin/Muon_reasoning/scripts/rr_surface_v4_e1s_20261021")  # reference E1 trainer
V3 = Path("/home/wenbin/Muon_reasoning/scripts/rr_surface_v3_20261021")
sys.path.insert(0, str(HERE))
import train_surface as e4  # noqa: E402


def load_e1():
    spec = importlib.util.spec_from_file_location("train_surface_e1", E1 / "train_surface.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def tiny():
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64))


def groups(opt):
    return [([id(p) for p in g["params"]], {k: v for k, v in g.items() if k != "params"}) for g in opt.param_groups]


class E4Optimizers(unittest.TestCase):
    def test_unchanged_core_mathematics(self):
        old = ast.parse((V3 / "trainer_review/train_fantastic_original.py").read_text(encoding="utf-8-sig"))
        new = ast.parse((HERE / "train_surface.py").read_text(encoding="utf-8"))
        olddefs = {x.name: x for x in old.body if isinstance(x, ast.FunctionDef)}
        newdefs = {x.name: x for x in new.body if isinstance(x, ast.FunctionDef)}
        for name in ("causal_target_loss", "_load_model", "_load_tokenizer", "_scheduler", "_collate"):
            self.assertEqual(ast.dump(olddefs[name]), ast.dump(newdefs[name]), name)
        e1defs = {x.name: x for x in ast.parse((E1 / "train_surface.py").read_text()).body
                  if isinstance(x, ast.FunctionDef)}
        for name in ("encode_example", "evaluate", "_save_checkpoint", "_restore_checkpoint", "_save_weights"):
            self.assertEqual(ast.dump(e1defs[name]), ast.dump(newdefs[name]), name)

    def test_all_path_identical_to_e1(self):
        e1 = load_e1()
        for optimizer, lr in (("adamw", 1e-4), ("muon", 1e-3)):
            model = tiny()
            kw = dict(checkpoint=Path("c"), train=Path("t"), dev=Path("d"), out_dir=Path("o"),
                      optimizer=optimizer, main_lr=lr)
            a_main, a_aux, a_part = e1._optimizers(model, e1.TrainConfig(**kw))
            b_main, b_aux, b_part = e4._optimizers(model, e4.TrainConfig(**kw))
            self.assertEqual(type(a_main), type(b_main))
            self.assertEqual(groups(a_main), groups(b_main))
            self.assertEqual(groups(a_aux), groups(b_aux))
            self.assertEqual(a_part, b_part)

    def test_component_partitions(self):
        names = {}
        for components, muon_suffixes in e4.MUON_COMPONENT_SUFFIXES.items():
            model = tiny()
            names = {id(p): n for n, p in model.named_parameters()}
            cfg = e4.TrainConfig(checkpoint=Path("c"), train=Path("t"), dev=Path("d"), out_dir=Path("o"),
                                 optimizer="muon", main_lr=3e-4, muon_components=components, adamw_hidden_lr=3e-5)
            main, aux, part = e4._optimizers(model, cfg)
            self.assertIsInstance(main, e4.MuonLM)
            muon = {names[id(p)] for g in main.param_groups for p in g["params"]}
            self.assertTrue(muon and all(n.endswith(muon_suffixes) for n in muon))
            self.assertEqual(len(aux.param_groups), 2)
            self.assertEqual(aux.param_groups[0]["lr"], 3e-5)
            self.assertEqual(aux.param_groups[1]["lr"], 3e-5)
            hidden_adamw = {names[id(p)] for p in aux.param_groups[1]["params"]}
            self.assertTrue(hidden_adamw and not any(n.endswith(muon_suffixes) for n in hidden_adamw))
            covered = muon | hidden_adamw | {names[id(p)] for p in aux.param_groups[0]["params"]}
            self.assertEqual(covered, set(names.values()))
            self.assertFalse(muon & hidden_adamw)
            self.assertEqual(len(muon) + len(hidden_adamw), 2 * 7)
            self.assertEqual(sorted(muon), part["muon_matrices"])
            for g in aux.param_groups:
                self.assertEqual((g["betas"], g["eps"], g["weight_decay"]), ((.9, .95), 1e-8, 0.0))
        cfg = e4.TrainConfig(checkpoint=Path("c"), train=Path("t"), dev=Path("d"), out_dir=Path("o"),
                             optimizer="muon", main_lr=3e-4, muon_components="qk", adamw_hidden_lr=1e-4)
        _, aux, _ = e4._optimizers(tiny(), cfg)
        sched = e4._scheduler(aux, 48, 682)
        for got, want in zip(sched.get_last_lr(), [3e-5 / 48, 1e-4 / 48]):
            self.assertAlmostEqual(got, want, places=15)

    def test_cli(self):
        cfg = e4._parse_args(["--checkpoint", "c", "--train", "t", "--dev", "d", "--out-dir", "o",
                              "--surface-manifest", "m", "--expected-source-manifest", "e",
                              "--optimizer", "muon", "--muon-components", "vo_ffn", "--adamw-hidden-lr", "3e-5"])
        self.assertEqual((cfg.muon_components, cfg.adamw_hidden_lr), ("vo_ffn", 3e-5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
