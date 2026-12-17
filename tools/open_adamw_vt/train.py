"""Full fine-tuning on VarTrace v1 from documented public base checkpoints."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
VT = HERE.parent / "e4f_code" / "vartrace"
sys.path[:0] = [str(HERE), str(VT), str(VT / "reuse"), str(HERE.parent / "analysis")]
from data import load_data
from optim import MuonLM
from probes import evaluate
from sources import identify, pretraining


def save(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def factor(index):
    if index < 48:
        return (index + 1) / 48
    return 0.1 + 0.45 * (1.0 + math.cos(math.pi * (index - 48) / (682 - 48)))


def optimizers(model, args):
    expected = {f"model.layers.{i}.{part}.weight"
                for i in range(model.config.num_hidden_layers)
                for part in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                             "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")}
    hidden, aux = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad or param.dtype != torch.float32:
            raise ValueError(f"Unexpected parameter: {name}")
        if name in expected and param.ndim == 2:
            expected.remove(name)
            hidden.append(param)
        elif name.startswith("model.layers.") and param.ndim == 2:
            raise ValueError(f"Unknown hidden matrix: {name}")
        else:
            aux.append(param)
    if expected:
        raise ValueError(f"Missing hidden matrices: {expected}")

    def adam(params, lr):
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), eps=1e-8,
                                 weight_decay=0., fused=True)
    main = (adam(hidden, args.lr) if args.optimizer == "adamw" else
            MuonLM(hidden, lr=args.lr, beta=.95, nesterov=True, ns_steps=5, weight_decay=0.))
    return main, adam(aux, args.aux_lr), {
        "hidden_matrices": len(hidden), "hidden_parameters": sum(p.numel() for p in hidden),
        "aux_parameters": sum(p.numel() for p in aux)}


def loss_for(model, rows, pad):
    # Right-padding is invisible to all supervised causal positions.
    length = max(len(ids) for ids, _ in rows)
    inputs = torch.tensor([ids + [pad] * (length - len(ids)) for ids, _ in rows],
                          device="cuda", dtype=torch.long)
    targets = [(i, j) for i, (ids, start) in enumerate(rows) for j in range(start, len(ids))]
    b, j = torch.tensor(targets, device="cuda", dtype=torch.long).unbind(1)
    inv_lengths = torch.tensor([1.0 / (len(ids) - start) for ids, start in rows], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        states = model.model(input_ids=inputs, use_cache=False).last_hidden_state
        logits = model.lm_head(states[b, j - 1])
        ce = F.cross_entropy(logits.float(), inputs[b, j], reduction="none")
    return (ce * inv_lengths[b]).sum() / 64


def run(args):
    if not 1 <= args.steps <= 682 or args.microbatch <= 0 or 64 % args.microbatch:
        raise ValueError("Use 1..682 steps and a microbatch dividing the global batch of 64")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.jsonl").exists():
        raise FileExistsError(f"Refusing to overwrite training results in {out}")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    kind = json.loads((args.model / "config.json").read_text())["model_type"]
    repo, rev = identify(args.model, kind)
    if kind == "qwen":
        from qwen_tokenizer import build_tokenizer
        from qwen7 import load_model
        tokenizer = build_tokenizer(args.model)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    encoded, info = load_data(tokenizer, args.data_dir, order_seed=args.seed, rotation=args.rotation)
    if len(encoded) != 682 * 64:
        raise ValueError("Incomplete training schedule")
    print("Loading", args.model, flush=True)
    if kind == "qwen":
        from offload import test
        if args.offload:
            with torch.random.fork_rng():
                test("cuda")
        model = load_model(args.model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, use_safetensors=True, dtype=torch.float32,
            attn_implementation="sdpa")
    model = model.cuda().train()
    if len(tokenizer) > model.config.vocab_size:
        raise ValueError("Tokenizer mismatch")
    main, aux, counts = optimizers(model, args)
    evaluator = evaluate
    if args.with_val:
        from selection_probes import evaluate_with_val
        evaluator = evaluate_with_val
    if args.offload:
        from offload import Offloaded
        main, aux = Offloaded(main), Offloaded(aux)
    code = [Path(sys.modules[m].__file__) for m in
            ("__main__", "sources", "data", "optim", "probes", "vt_task", "vt_generate", "vt_rescore",
             "qwen7", "qwen_tokenizer", "offload", "selection_probes")
            if m in sys.modules]
    cfg = dict(vars(args), repo=repo, pretrain_optimizer=pretraining(repo), data=info, partition=counts, torch=torch.__version__,
               transformers=transformers.__version__, cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(), devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
               fp32_matmul=torch.get_float32_matmul_precision(), autocast="bf16",
               global_batch=64, warmup=48, schedule_steps=682, clip=1., weight_decay=0.,
               code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in code})
    for filename in ("REVISION", "files.json"):
        file = args.model / filename
        if file.exists():
            cfg[filename] = file.read_text().strip() if filename == "REVISION" else json.loads(file.read_text())
    save(out / "config.json", cfg)
    print("Start", counts, flush=True)
    pad = tokenizer.eos_token_id
    start = time.monotonic()
    with (out / "metrics.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        for step in range(1, args.steps + 1):
            rows = sorted(encoded[(step-1)*64:step*64], key=lambda r: len(r[0]))
            scale = factor(step - 1)
            for opt, rate in ((main, args.lr), (aux, args.aux_lr)):
                opt.param_groups[0]["lr"] = rate * scale
            total = torch.zeros((), device="cuda")
            for i in range(0, 64, args.microbatch):
                loss = loss_for(model, rows[i:i + args.microbatch], pad)
                loss.backward()
                total += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            main.step()
            aux.step()
            model.zero_grad(set_to_none=True)
            row = dict(step=step, train_loss=total.item(), grad_norm=norm.item(), lr=args.lr*scale,
                       aux_lr=args.aux_lr*scale, target_tokens=sum(len(x)-n for x, n in rows),
                       seconds=time.monotonic()-start, peak_gib=torch.cuda.max_memory_allocated()/2**30)
            print(json.dumps(row), file=log)
            if step <= 3 or step % 5 == 0 or step in (args.quick_step, args.steps):
                print(json.dumps(row), flush=True)
            if step in (args.quick_step, args.steps):
                quick = step != args.steps
                result = evaluator(model, tokenizer, args.data_dir, out, step, quick)
                print("Evaluation", step, result, flush=True)
                save(out / f"step{step:04d}.json", result)
                if not args.no_save_weights:
                    tmp = out / f"weights{step:04d}.partial"
                    torch.save(model.state_dict(), tmp)
                    tmp.replace(out / f"weights{step:04d}.pt")
    save(out / "COMPLETE.json", dict(step=args.steps, consumed=args.steps*64, results=result,
                                    peak_gib=torch.cuda.max_memory_allocated()/2**30,
                                    seconds=time.monotonic()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data-dir", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--optimizer", required=True, choices=("adamw", "muon"))
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--aux-lr", type=float, default=3e-5)
    parser.add_argument("--steps", type=int, default=682)
    parser.add_argument("--quick-step", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument("--rotation", type=int, choices=range(4), default=0)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--no-save-weights", action="store_true")
    parser.add_argument("--offload", action="store_true", help="Keep optimizer states in host RAM between updates")
    parser.add_argument("--with-val", action="store_true", help="Add the disjoint S panel for LR selection")
    run(parser.parse_args())
