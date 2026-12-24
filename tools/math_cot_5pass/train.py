"""Full GSM8K SFT for the original SmolLM3 study and pinned Table 1 bases."""
import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import transformers

if __package__:
    from . import evaluation, mathdata
else:
    import evaluation
    import mathdata


HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "open_adamw_vt" / "train.py"
GROUPS = "ABCDE"
BATCH = 64
HORIZON = 500
WARMUP = 10
AUX_LR = 3e-5


def original_trainer():
    """Load the project's optimizers and loss without importing this train.py again."""
    spec = importlib.util.spec_from_file_location("vartrace_trainer", ORIGINAL)
    trainer = importlib.util.module_from_spec(spec)
    # The original script adds its own import directories to sys.path.
    previous = sys.path.copy()
    try:
        spec.loader.exec_module(trainer)
    finally:
        sys.path[:] = previous
    return trainer


def factor(step):
    """One-based step, common to both optimizers and continuations."""
    if not 1 <= step <= HORIZON:
        raise ValueError(f"Invalid LR step {step}")
    if step <= WARMUP:
        return step / WARMUP
    progress = (step - WARMUP) / (HORIZON - WARMUP)
    return 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress))


def schedule(data, seed, first, smoke=False):
    """Precompute paired orders with RNGs independent of evaluation and dropout."""
    start = GROUPS.index(first)
    order = GROUPS[start:] + GROUPS[:start]
    if any(len(data[g]) != 1280 for g in GROUPS):
        raise ValueError("Expected five 1,280-question groups")
    train = [row for g in GROUPS for row in data[g]]
    if len({r["id"] for r in train}) != 6400:
        raise ValueError("Duplicate training ID")

    def shuffled(rows, key):
        items = rows.copy()
        random.Random(f"gsm8k:{seed}:{key}").shuffle(items)
        return items

    main = [row for g in order for row in shuffled(data[g], f"group-{g}")]
    prefix = main[:1280]
    if smoke:
        # Keep one shared batch then one fresh vs one repeated batch.
        shared = prefix[:BATCH]
        return shared + main[1280:1280+BATCH], shared + shuffled(shared, "smoke")
    repeat = prefix.copy()
    for epoch in range(2, 6):
        main.extend(shuffled(train, f"main-{epoch}"))
        repeat.extend(shuffled(data[first], f"repeat-{epoch}"))
    return main, repeat


def digest(rows):
    return hashlib.sha256(json.dumps([r["id"] for r in rows]).encode()).hexdigest()


def rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state()


def restore_rng(state):
    python, numpy, cpu, cuda = state
    random.setstate(python)
    np.random.set_state(numpy)
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(cuda)


def cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_copy(v) for v in value)
    return value


def snapshot(model, opts, step, microbatch, order):
    # The closed-form schedule has no mutable state beyond its absolute step.
    cursor = step * BATCH
    return dict(step=step, cursor=cursor, prefix=digest(order[:cursor]), rng=rng_state(),
                microbatch=microbatch, model=cpu_copy(model.state_dict()),
                opts=[cpu_copy(opt.state_dict()) for opt in opts])


def restore(state, model, opts, order):
    step = state["step"]
    if state["cursor"] != step * BATCH or digest(order[:state["cursor"]]) != state["prefix"]:
        raise RuntimeError("Repeat schedule does not share the saved prefix")
    model.zero_grad(set_to_none=True)
    # Free the end-of-main optimizer tensors before transferring the snapshot.
    for opt in opts:
        opt.state.clear()
    torch.cuda.empty_cache()
    model.load_state_dict(state["model"], strict=True)
    for opt, saved in zip(opts, state["opts"], strict=True):
        opt.load_state_dict(saved)
    model.train()
    restore_rng(state["rng"])
    return step, state["microbatch"]


def backward(loss_for, model, rows, pad, microbatch):
    loss_sum = torch.zeros((), device="cuda")
    for i in range(0, BATCH, microbatch):
        loss = loss_for(model, rows[i:i + microbatch], pad)
        loss.backward()
        loss_sum += loss.detach()
    return loss_sum.item()


def update(loss_for, model, opts, examples, step, peak, pad, microbatch):
    # Sorting never moves items between optimizer updates.
    rows = sorted(((r["ids"], r["start"]) for r in examples), key=lambda r: len(r[0]))
    if len(rows) != BATCH:
        raise RuntimeError("Incomplete global batch")
    scale = factor(step)
    for opt, rate in zip(opts, (peak, AUX_LR), strict=True):
        opt.param_groups[0]["lr"] = scale * rate
    before = rng_state()
    while True:
        try:
            loss = backward(loss_for, model, rows, pad, microbatch)
            break
        except torch.cuda.OutOfMemoryError:
            if microbatch == 1:
                raise
        # No optimizer has stepped yet. Replay the entire update with less padding.
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        restore_rng(before)
        microbatch //= 2
        print(f"OOM at step {step}, retrying with microbatch {microbatch}", flush=True)
    if not math.isfinite(loss):
        raise FloatingPointError(f"Nonfinite loss at step {step}")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    for opt in opts:
        opt.step()
    model.zero_grad(set_to_none=True)
    return dict(step=step, train_loss=loss, grad_norm=norm.item(), lr=peak*scale,
                aux_lr=AUX_LR*scale, microbatch=microbatch, order_sha256=digest(examples),
                target_tokens=sum(len(ids)-n for ids, n in rows),
                nonpad_tokens=sum(len(ids) for ids, _ in rows))


def run(args, followup=None):
    if getattr(args, "table1", False):
        if followup is not None:
            raise ValueError("Table 1 uses its own five-pass trajectory")
        if __package__:
            from . import table1_train
        else:
            import table1_train
        return table1_train.run(args, sys.modules[__name__])
    if args.microbatch < 1 or BATCH % args.microbatch or args.eval_batch_size < 1:
        raise ValueError("microbatch must divide 64 and evaluation batch size must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Expected a positive finite peak LR")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA GPU is required")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("metrics.jsonl", "COMPLETE.json", "config.json")):
        raise FileExistsError(f"Refusing to overwrite {out}")
    start_time = time.monotonic()
    trainer = original_trainer()
    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    kind = json.loads((args.model / "config.json").read_bytes())["model_type"]
    repo, rev = trainer.identify(args.model, kind)
    if repo != "HuggingFaceTB/SmolLM3-3B-Base":
        raise ValueError(f"Unexpected model {repo}")
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    data = mathdata.load_data(tokenizer, args.data_dir)
    if len(data["dev"]) != 1073 or len(data["test"]) != 1319:
        raise ValueError("Incomplete evaluation splits")
    main, repeat = schedule(data, args.seed, args.first, args.smoke)
    fixed = {g: random.Random(f"gsm8k:probe:{g}").sample(data[g], 128) for g in GROUPS}
    panels = dict(train=[r for g in GROUPS for r in fixed[g]], first=fixed[args.first],
                  dev=data["dev"], test=data["test"])
    if args.smoke:
        panels = {k: rows[:2] for k, rows in panels.items()}
        panels["first"] = main[:2]
        # Exercise the test code path with dev items before rate selection.
        panels["test"] = panels["dev"]
    formal = args.mode == "formal"
    fork = 1 if args.smoke else 20
    epoch = len(repeat) // BATCH
    last = len(main) // BATCH
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True, dtype=torch.float32,
        attn_implementation="sdpa").cuda().train()
    if len(tokenizer) > model.config.vocab_size or tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer mismatch")
    args.aux_lr = AUX_LR
    opt, aux, partition = trainer.optimizers(model, args)
    opts = (opt, aux)
    files = (Path(__file__).resolve(), HERE / "mathdata.py", HERE / "evaluation.py",
             ORIGINAL, Path(sys.modules["optim"].__file__).resolve())
    cfg = dict(vars(args), repo=repo, revision=rev, partition=partition,
               gpu=torch.cuda.get_device_name(), devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
               torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
               fp32_matmul=torch.get_float32_matmul_precision(), autocast="bf16",
               batch=BATCH, warmup=WARMUP, schedule_steps=HORIZON, clip=1., weight_decay=0.,
               main_steps=last, fork_step=fork if formal else None, repeat_end=epoch if formal else None,
               main_order_sha256=digest(main), repeat_order_sha256=digest(repeat) if formal else None,
               train_probe_ids=[r["id"] for r in panels["train"]],
               first_probe_ids=[r["id"] for r in panels["first"]],
               code_sha256={p.relative_to(HERE.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in files})
    if followup is not None:
        return followup(args, cfg, model, tokenizer, panels, main, opts, trainer)
    trainer.save(out / "config.json", cfg)
    results = {}

    def measure(branch, step):
        if not args.smoke and step % 10:
            return
        targets = {}
        if branch == "main":
            targets["train"] = formal and step > 0 and step % epoch == 0
        if formal:
            if step <= epoch:
                targets["first"] = step in (fork, epoch)
            if step == fork or step % epoch == 0:
                targets.update(dev=True, test=True)
        elif step == last:
            targets["dev"] = True
        before = rng_state()
        try:
            for name, generate in targets.items():
                tag = f"{branch}_{step:04d}_{name}"
                summary = evaluation.evaluate(model, tokenizer, panels[name], out, tag,
                                              generate=generate, batch_size=args.eval_batch_size,
                                              max_new_tokens=12 if args.smoke else 512)
                if summary["n"] != len(panels[name]) or not math.isfinite(summary["nll"]):
                    raise RuntimeError(f"Incomplete evaluation {tag}")
                if generate and not 0 <= summary["accuracy"] <= 1:
                    raise RuntimeError(f"Invalid accuracy {tag}")
                results[tag] = summary
                print(tag, json.dumps(summary, allow_nan=False), flush=True)
        finally:
            restore_rng(before)
            model.train()

    micro = args.microbatch
    checkpoint = None
    with (out / "metrics.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        measure("main", 0)
        for branch, order in [("main", main)] + ([("repeat", repeat)] if formal else []):
            first_step = 1
            if branch == "repeat":
                saved_step, micro = restore(checkpoint, model, opts, order)
                checkpoint = None
                first_step = saved_step + 1
                print(f"Restored shared state at step {saved_step}", flush=True)
            for step in range(first_step, len(order) // BATCH + 1):
                rows = order[(step-1)*BATCH:step*BATCH]
                entry = update(trainer.loss_for, model, opts, rows, step, args.lr,
                               tokenizer.eos_token_id, micro)
                micro = entry["microbatch"]
                entry.update(branch=branch, seconds=time.monotonic()-start_time,
                             peak_gib=torch.cuda.max_memory_allocated()/2**30)
                record = json.dumps(entry, allow_nan=False)
                print(record, file=log)
                if step <= 3 or step % 5 == 0:
                    print(record, flush=True)
                measure(branch, step)
                if formal and branch == "main" and step == fork:
                    checkpoint = snapshot(model, opts, step, micro, main)
                    print(f"Saved shared state in RAM at step {step}", flush=True)
    dev = results[f"main_{last:04d}_dev"]
    complete = dict(mode=args.mode, smoke=args.smoke, optimizer=args.optimizer, lr=args.lr,
                    first=args.first, seed=args.seed, steps=last + (epoch-fork if formal else 0),
                    dev_accuracy=dev["accuracy"], dev_nll=dev["nll"], evaluations=results,
                    seconds=time.monotonic()-start_time, peak_gib=torch.cuda.max_memory_allocated()/2**30)
    trainer.save(out / "COMPLETE.json", complete)
    print("Complete", out, "dev accuracy", dev["accuracy"], "dev NLL", dev["nll"], flush=True)


def parse_args(modes=("tune", "formal"), description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    for name in ("model", "data-dir", "out-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--optimizer", choices=("adamw", "muon"), required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--first", choices=list(GROUPS), required=True)
    parser.add_argument("--mode", choices=modes, required=True)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--smoke", action="store_true")
    if modes == ("tune", "formal"):
        table1 = parser.add_argument_group("Pinned Table 1 bases")
        table1.add_argument("--table1", action="store_true", default=argparse.SUPPRESS)
        table1.add_argument("--base-size", choices=("130m", "300m", "520m", "1.2b"), default=argparse.SUPPRESS)
        table1.add_argument("--pretrain-source", choices=("adamw", "muon"), default=argparse.SUPPRESS)
        table1.add_argument("--model-manifest", type=Path, default=argparse.SUPPRESS)
        table1.add_argument("--steps", type=int, default=argparse.SUPPRESS)
        table1.add_argument("--evaluate-only", action="store_true", default=argparse.SUPPRESS)
    args = parser.parse_args()
    options = dict(base_size=None, pretrain_source=None, model_manifest=None, steps=None, evaluate_only=False)
    if getattr(args, "table1", False):
        for key, default in options.items():
            if not hasattr(args, key):
                setattr(args, key, default)
    elif any(hasattr(args, key) for key in options):
        parser.error("Table 1 options require --table1")
    return args


if __name__ == "__main__":
    run(parse_args())
