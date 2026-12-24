"""Pinned Llama bases on the original five-pass GSM8K main trajectory."""
import json
import math
import os
from pathlib import Path
import random
from statistics import fmean
import sys
import time

if __package__:
    from . import compute_budget, matched_plan, mathdata, transfer_eval
else:
    import compute_budget
    import matched_plan
    import mathdata
    import transfer_eval


HERE = Path(__file__).resolve().parent
ANCHORS = (0, *matched_plan.ANCHORS)
SEED_TUNE = matched_plan.SEED - 1
MICRO = matched_plan.MICRO
EVAL_BATCH = 64
SPLIT_SIZES = {"train": 6400, "train_probe": 640, "dev": 1073, "test": 1319}
STAT_FIELDS = ("st_size", "st_mtime_ns", "st_ctime_ns", "st_dev", "st_ino")
MODEL_METADATA = ("repo", "revision", "sha256")


def read(path):
    return json.loads(path.read_bytes())


def base_source(args):
    """Authorize only the selected pinned base and check its prepared local files."""
    sources = read(HERE / "transfer_sources.json")
    matches = [s for s in sources["bases"]
               if (s["size"], s["pretrain"]) == (args.base_size, args.pretrain_source)]
    if len(matches) != 1:
        raise ValueError("Specify exactly one pinned Table 1 base")
    spec, = matches
    manifest = args.model_manifest or args.model.parent.parent / "model_manifest.json"
    receipt = None
    if manifest.is_file():
        observed = [row for row in read(manifest)["models"]
                    if (row["size"], row["pretrain"]) == (spec["size"], spec["pretrain"])]
        if len(observed) != 1:
            raise ValueError(f"Missing or duplicate base receipt in {manifest}")
        receipt, = observed
        if (receipt["status"] != "verified"
                or Path(receipt["local_path"]).resolve() != args.model.resolve()
                or receipt["observed_sha256"] != spec["sha256"]
                or any(receipt[k] != spec[k] for k in MODEL_METADATA)):
            raise ValueError(f"Base receipt does not match the pinned source in {manifest}")
    elif args.model_manifest is not None:
        raise FileNotFoundError(manifest)
    for name, expected in spec["sha256"].items():
        path = args.model / name
        is_model = name == "model.safetensors"
        stats = path.stat()
        if is_model and stats.st_size != spec["model_bytes"]:
            raise ValueError(f"Unexpected weight file size: {path}")
        # A device ID may differ across mounts, so rehash if the receipt cannot
        # account for the file on this host. Small metadata files are always hashed.
        if is_model and receipt and receipt["file_stats"][name] == {
            key: getattr(stats, key) for key in STAT_FIELDS
        }:
            continue
        if transfer_eval.sha(path) != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")
    extra = set(args.model.glob("*.safetensors")) - {args.model / "model.safetensors"}
    for name in ("adapter_config.json", "generation_config.json", "model.safetensors.index.json"):
        if (args.model / name).exists():
            extra.add(args.model / name)
    if extra:
        raise ValueError(f"Unexpected model or generation files: {sorted(extra)}")
    return spec


def load(train, args, spec):
    torch = train.torch
    transformer = train.transformers
    options = dict(local_files_only=True, trust_remote_code=False)
    config = transformer.AutoConfig.from_pretrained(args.model, **options)
    if config.model_type != "llama" or config.tie_word_embeddings:
        raise ValueError("Expected a pinned Llama base with separate embedding and output weights")
    tokenizer = transformer.AutoTokenizer.from_pretrained(args.model, use_fast=True, **options)
    if (not tokenizer.is_fast or tokenizer.eos_token_id != config.eos_token_id
            or tokenizer.pad_token_id not in (None, tokenizer.eos_token_id)
            or len(tokenizer) > config.vocab_size):
        raise ValueError(f"Unexpected tokenizer for {spec['repo']}")
    model, info = transformer.AutoModelForCausalLM.from_pretrained(
        args.model, config=config, use_safetensors=True, dtype=torch.float32,
        attn_implementation="sdpa", output_loading_info=True, **options)
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Checkpoint did not load exactly: {info}")
    return model.cuda(), tokenizer


def validate_args(train, args):
    if not args.base_size or not args.pretrain_source or args.smoke:
        raise ValueError("Specify --base-size and --pretrain-source; use --steps 1 for the single-step smoke")
    if args.microbatch != MICRO or args.eval_batch_size != EVAL_BATCH:
        raise ValueError("The Table 1 protocol requires microbatch 8 and evaluation batch size 64")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Expected a positive finite peak learning rate")
    if args.steps not in (None, 1, train.HORIZON):
        raise ValueError("Use one update for smoke testing or 500 updates for the full schedule")
    if args.mode == "tune":
        if args.seed != SEED_TUNE or args.first != "A" or args.evaluate_only:
            raise ValueError("Calibration and smoke use seed 20261222 and rotation A, without held-out scoring")
    elif args.seed != matched_plan.SEED + train.GROUPS.index(args.first) or args.steps == 1:
        raise ValueError("Each formal seed requires its paired A–E rotation and all 500 updates")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise RuntimeError("Run with HF_HUB_OFFLINE=1")
    if train.torch.cuda.device_count() != 1 or not train.torch.cuda.is_bf16_supported():
        raise RuntimeError("Allocate exactly one visible BF16-capable CUDA GPU")


def prepare(train, args):
    trainer = train.original_trainer()
    random.seed(args.seed)
    train.np.random.seed(args.seed % 2**32)
    train.torch.manual_seed(args.seed)
    train.torch.set_num_threads(4)
    train.torch.set_float32_matmul_precision("high")
    spec = base_source(args)
    model, tokenizer = load(train, args, spec)
    return trainer, spec, model, tokenizer


def train_main(train, args, trainer, spec, model, tokenizer):
    start = time.monotonic()
    out = args.out_dir
    formal = args.mode == "formal"
    horizon = args.steps or train.HORIZON
    data = mathdata.load_data(tokenizer, args.data_dir, include_dev=False, include_test=False)
    main, _ = train.schedule(data, args.seed, args.first)
    args.aux_lr = train.AUX_LR
    primary, auxiliary, partition = trainer.optimizers(model, args)
    expected_type = train.torch.optim.AdamW if args.optimizer == "adamw" else trainer.MuonLM
    if not isinstance(primary, expected_type) or not isinstance(auxiliary, train.torch.optim.AdamW):
        raise RuntimeError("Optimizer differs from the requested protocol")
    files = [Path(train.__file__), Path(__file__), HERE / "evaluation.py", HERE / "mathdata.py",
             HERE / "gsm8k_split.csv", HERE / "transfer_sources.json", HERE / "compute_budget.py",
             HERE / "matched_plan.py", train.ORIGINAL, Path(sys.modules["optim"].__file__)]
    cfg = dict(vars(args), **{key: spec[key] for key in MODEL_METADATA},
               size=spec["size"], pretrain=spec["pretrain"], partition=partition,
               gpu=train.torch.cuda.get_device_name(), devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
               torch=train.torch.__version__, transformers=train.transformers.__version__,
               cuda=train.torch.version.cuda, main_steps=horizon, batch=train.BATCH,
               data_sha256={k: mathdata.HASHES[k] for k in ("train.jsonl", "test.jsonl", "gsm8k_split.csv")},
               warmup=train.WARMUP, schedule_steps=train.HORIZON, clip=1., weight_decay=0.,
               fp32_matmul=train.torch.get_float32_matmul_precision(), autocast="bf16",
               main_order_sha256=train.digest(main), primary_optimizer=type(primary).__name__,
               aux_optimizer=type(auxiliary).__name__,
               code_sha256={p.relative_to(HERE.parent).as_posix(): transfer_eval.sha(p) for p in files})
    layout = read(args.model / "config.json")
    layout["partition"] = partition
    curves = {arm: compute_budget.cumulative(layout, main, arm, MICRO) for arm in matched_plan.ARMS}
    costs = curves[args.optimizer]
    caps = [curves["adamw"][i] for i in ANCHORS]
    brackets = [matched_plan.cost_bracket(costs, cap) for cap in caps]
    checkpoints = sorted(set(ANCHORS).union(*(bracket[:2] for bracket in brackets)))
    if formal:
        cfg["train_probe_ids"] = [r["id"] for r in fixed_probe(data, train.GROUPS)]
        transfer_eval.save(out / "budget.json", dict(cumulative=curves, anchors=ANCHORS, caps=caps,
                                                    brackets=brackets, planned_eval_steps=checkpoints))
    trainer.save(out / "config.json", cfg)
    model.train()
    losses = []
    with (out / "metrics.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        for step in range(1, horizon + 1):
            rows = main[(step - 1) * train.BATCH:step * train.BATCH]
            metric = train.update(trainer.loss_for, model, (primary, auxiliary), rows,
                                  step, args.lr, tokenizer.eos_token_id, MICRO)
            if metric["microbatch"] != MICRO:
                raise RuntimeError("Microbatch changed and invalidated pairing and FLOP counts")
            metric.update(branch="main", seconds=time.monotonic() - start, cumulative_flops=costs[step],
                          peak_gib=train.torch.cuda.max_memory_allocated() / 2**30)
            losses.append(metric["train_loss"])
            record = json.dumps(metric, allow_nan=False)
            print(record, file=log)
            if step <= 3 or step % 10 == 0:
                print(record, flush=True)
            if formal and step in checkpoints:
                save_checkpoint(train.torch, model, out, step)
    complete = {k: cfg[k] for k in (*MODEL_METADATA, "size", "pretrain", "seed", "first", "optimizer",
                                    "mode", "lr", "main_order_sha256", "gpu", "devices")}
    complete.update(steps=horizon, seconds=time.monotonic() - start,
                    train_loss_last10_mean=fmean(losses[-10:]) if horizon >= 10 else None)
    if formal:
        complete.update(checkpoints={step: str(checkpoint_path(out, step).relative_to(out))
                                     if step else "pinned_base" for step in checkpoints})
    transfer_eval.save(out / ("TRAINED.json" if formal else "COMPLETE.json"), complete)


def fixed_probe(data, groups):
    return [row for g in groups for row in random.Random(f"gsm8k:probe:{g}").sample(data[g], 128)]


def checkpoint_path(out, step):
    return out / "checkpoints" / f"step_{step:04d}.pt"


def save_checkpoint(torch, model, out, step):
    path = checkpoint_path(out, step)
    path.parent.mkdir(exist_ok=True)
    partial = path.with_suffix(".partial")
    torch.save(model.state_dict(), partial)
    partial.replace(path)
    print(f"Saved step {step} weights", flush=True)


def evaluate_main(train, args, trainer, spec, model, tokenizer):
    del trainer
    start = time.monotonic()
    out = args.out_dir
    trained = read(out / "TRAINED.json")
    cfg = read(out / "config.json")
    budget = read(out / "budget.json")
    for key in (*MODEL_METADATA, "size", "pretrain"):
        if cfg[key] != spec[key] or cfg[key] != trained[key]:
            raise ValueError(f"Evaluation base differs from the training base: {key}")
    for key in ("optimizer", "lr", "seed", "first", "mode"):
        if cfg[key] != getattr(args, key) or cfg[key] != trained[key]:
            raise ValueError(f"Evaluation parameters differ from training: {key}")
    for name, expected in cfg["code_sha256"].items():
        if transfer_eval.sha(HERE.parent / name) != expected:
            raise ValueError(f"Training code changed before evaluation: {name}")
    steps = budget["planned_eval_steps"]
    if (trained["steps"] != train.HORIZON or not set(ANCHORS).issubset(steps)
            or steps != sorted(int(s) for s in trained["checkpoints"])):
        raise ValueError("Incomplete training or checkpoint schedule")
    data = mathdata.load_data(tokenizer, args.data_dir)
    panels = dict(train=[row for group in train.GROUPS for row in data[group]],
                  train_probe=fixed_probe(data, train.GROUPS), dev=data["dev"], test=data["test"])
    if ([r["id"] for r in panels["train_probe"]] != cfg["train_probe_ids"]
            or any(len(p) != SPLIT_SIZES[key] for key, p in panels.items())):
        raise ValueError("Evaluation panels differ from the fixed protocol")
    results = {}
    for step in steps:
        splits = tuple(panels) if step in ANCHORS else ("dev", "test")
        pending = []
        for split in splits:
            tag = f"main_{step:04d}_{split}"
            summary_path = out / f"{tag}.json"
            if summary_path.exists() and (out / f"{tag}.jsonl").exists():
                results[tag] = read(summary_path)
            else:
                pending.append((split, tag))
        if pending and step:
            state = train.torch.load(checkpoint_path(out, step), map_location="cpu", weights_only=True, mmap=True)
            model.load_state_dict(state, strict=True)
            del state
        for split, tag in pending:
            results[tag] = train.evaluation.evaluate(model, tokenizer, panels[split], out, tag,
                                                      generate=split in ("dev", "test"),
                                                      batch_size=EVAL_BATCH)
            print(tag, json.dumps(results[tag], allow_nan=False), flush=True)
        for split in splits:
            summary = results[f"main_{step:04d}_{split}"]
            if (summary["n"] != SPLIT_SIZES[split] or not 0 <= summary["nll"] < math.inf
                    or (split in ("dev", "test") and any(not 0 <= summary[k] <= 1 for k in
                        ("accuracy", "parse_failure_rate", "truncation_rate")))):
                raise ValueError(f"Incomplete evaluation for {step} {split}")
    transfer_eval.save(out / "COMPLETE.json", dict(trained, evaluations=results,
                       eval_seconds=time.monotonic() - start,
                       eval_gpu=train.torch.cuda.get_device_name(),
                       eval_devices=os.environ.get("CUDA_VISIBLE_DEVICES")))


def run(args, train):
    validate_args(train, args)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / "COMPLETE.json").exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    if args.evaluate_only:
        if not (out / "TRAINED.json").is_file():
            raise FileNotFoundError(out / "TRAINED.json")
    elif any((out / name).exists() for name in ("metrics.jsonl", "config.json", "TRAINED.json")):
        raise FileExistsError(f"Refusing to overwrite {out}")
    prepare_result = prepare(train, args)
    work = evaluate_main if args.evaluate_only else train_main
    return work(train, args, *prepare_result)
