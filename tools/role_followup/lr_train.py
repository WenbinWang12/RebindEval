"""Run a fixed-budget VarTrace E4F Spectral learning-rate control cell."""
from __future__ import annotations

import argparse
from contextlib import closing
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import torch
from safetensors.torch import save_file

from . import panel, sources

BASE = "300m-adamw"
BASE_REVISION = "bbaf9e556f0bada88639104d6bda6aa5583f188f"
HORIZON = 682
ORDER_SEED = 20261023
TRAINING_SEED = 20261022
GLOBAL_BATCH = 64
MICROBATCH = 8
EVAL_STEPS = (20, 30, 45, 70, 100, 150, 220, 320, 460, 682)
POWERS = (0., .5, 1.)
LR_LABELS = {1e-4: "1e-4", 3e-4: "3e-4", 1e-3: "1e-3"}


def arm_id(rotation, power, lr):
    if rotation not in (0, 2) or power not in POWERS or lr not in LR_LABELS or (rotation == 2 and lr != 3e-4):
        raise ValueError(f"Unregistered treatment: rotation={rotation}, p={power}, lr={lr}")
    return f"k{rotation}-o23_lr{LR_LABELS[lr]}_p{power:g}"


def atomic_write(path, write):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        write(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def dump(path, value):
    atomic_write(path, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n"))


def recover_jsonl(path, keep, recovery):
    """Save the original log when rolling back an incomplete checkpoint interval."""
    if not path.exists():
        if keep:
            raise ValueError(f"Missing committed history: {path}")
        return []
    lines = path.read_bytes().splitlines(keepends=True)
    if len(lines) < keep:
        raise ValueError(f"Checkpoint history is shorter than its committed cursor: {path}")
    if len(lines) != keep:
        recovery.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, recovery / path.name)
        atomic_write(path, lambda p: p.write_bytes(b"".join(lines[:keep])))
    return lines[:keep]


@torch.no_grad()
def displacement(parameters, reference, hidden_indices):
    deltas = torch._foreach_sub(parameters, reference)
    per_tensor = torch.stack(torch._foreach_norm(deltas, 2)).double().square()
    all_norm = per_tensor.sum().sqrt()
    hidden_norm = per_tensor.index_select(0, hidden_indices).sum().sqrt()
    return torch.stack((all_norm, hidden_norm)).tolist()


def save_weights(folder, model, base, step):
    from safetensors import safe_open

    temp = folder.with_name(f".{folder.name}.{os.getpid()}.tmp")
    temp.mkdir(exist_ok=False)
    try:
        with safe_open(str(base / "model.safetensors"), framework="pt") as original:
            names = list(original.keys())
        state = model.state_dict()
        if any(state[name].dtype != torch.float32 for name in names):
            raise TypeError("Model checkpoint has non-FP32 weights")
        weights = {name: state[name].detach().to("cpu").contiguous() for name in names}
        save_file(weights, str(temp / "model.safetensors"), metadata={"format": "pt"})
        del weights
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            if (base / name).is_file():
                shutil.copyfile(base / name, temp / name)
        sha = sources.sha(temp / "model.safetensors")
        dump(temp / "checkpoint.json", {"step": step, "sha256": sha, "dtype": "float32"})
        os.replace(temp, folder)
        return sha
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def run_cell(root, rotation, power, lr, smoke_steps):
    # Import the original trainer with the same module search path as worker_e1.py.
    sys.path.insert(0, str(panel.VT))
    import train_surface as surface
    from surface_contract import EventLedger, validate_manifest
    from safetensors import safe_open
    import transformers

    cell = arm_id(rotation, power, lr)
    directory = root / ("smoke" if smoke_steps else "arms") / cell
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _train(root, directory, rotation, power, lr, smoke_steps, surface, EventLedger, validate_manifest,
               safe_open, transformers.__version__)


def _train(root, out, rotation, power, lr, smoke_steps, surface, EventLedger, validate_manifest, safe_open, tf_version):
    final_step = smoke_steps or HORIZON
    nodes = (smoke_steps,) if smoke_steps else EVAL_STEPS
    data = root / "vt"
    panel.validate(data)
    schedule = data / "schedules" / f"schedule_k{rotation}_s{ORDER_SEED}.jsonl"
    cfg_data = {
        "rotation": rotation, "order_seed": ORDER_SEED, "spectral_power": power, "main_lr": lr,
        "optimizer": "spectral", "spectral_anneal_steps": 0, "steps": final_step, "schedule_total_steps": HORIZON,
        "warmup_steps": 48, "global_batch_size": GLOBAL_BATCH, "microbatch_size": MICROBATCH,
        "training_seed": TRAINING_SEED, "aux_lr": 3e-5, "weight_decay": 0., "gradient_clip": 1.,
        "beta": .95, "nesterov": True, "matmul_precision": "tf32", "attention": "sdpa",
        "evaluation_steps": list(nodes), "schedule_sha256": sources.sha(schedule),
        "torch": str(torch.__version__), "transformers": tf_version,
    }
    registry = json.loads((panel.VT / "TRAINER_CODE_SHA256.json").read_text())
    for filename, sha256 in registry["files"].items():
        if sources.sha(panel.VT / filename) != sha256:
            raise ValueError(f"Registered E4F implementation changed: {filename}")
    cfg_data["trainer_code_sha256"] = registry["files"]
    cfg_data["runner_sha256"] = sources.sha(Path(__file__))
    base, receipt = sources.stage(BASE, "base")
    if receipt["revision"] != BASE_REVISION or receipt["repo"] != "OptimizerStudy/adamw_300m_4":
        raise ValueError("An unregistered pretraining revision was returned")
    cfg_data["base"] = receipt
    key = surface.canonical_sha256(cfg_data)
    complete = out / "run_manifest.json"
    if complete.is_file():
        old = json.loads(complete.read_text())
        if old["status"] != "pass" or old["recipe_sha256"] != key:
            raise ValueError("Existing completion receipt differs from this cell")
        print(f"{out.name} already complete", flush=True)
        return

    recipe = out / "recipe.json"
    if recipe.is_file() and json.loads(recipe.read_text()) != cfg_data:
        raise ValueError("Attempted to resume with different inputs or environment")
    dump(recipe, cfg_data)
    cfg = surface.TrainConfig(
        checkpoint=base, train=data / "train.jsonl", dev=data / "dev_monitor.jsonl", out_dir=out,
        schedule=schedule, distribution="balanced", source="A", optimizer="spectral", main_lr=lr,
        spectral_power=power, weight_decay=0., aux_lr=3e-5, gradient_clip=1., global_batch_size=GLOBAL_BATCH,
        microbatch_size=MICROBATCH, seed=TRAINING_SEED, steps=final_step, schedule_total_steps=HORIZON,
        warmup_steps=48, matmul_precision="tf32", surface_manifest=data / "manifest.json",
    )
    contract = validate_manifest(
        cfg.surface_manifest, train=cfg.train, dev=cfg.dev, schedule=schedule, distribution=cfg.distribution,
        steps=final_step, schedule_total_steps=HORIZON, global_batch_size=GLOBAL_BATCH,
    )
    if (contract["rotation"], contract["order_seed"], contract["events"]) != (rotation, ORDER_SEED, HORIZON * GLOBAL_BATCH):
        raise ValueError("Manifest has the wrong rotation, order seed, or horizon")

    surface._init_distributed()
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    surface._seed_everything(TRAINING_SEED)
    tokenizer = surface._load_tokenizer(base)
    model = surface._load_model(base, device, "sdpa")
    if len(tokenizer) != model.get_input_embeddings().weight.shape[0]:
        raise ValueError("Pretraining tokenizer/model vocabulary mismatch")
    unique_rows = surface._read_jsonl(cfg.train)
    by_id = {item["id"]: item for item in unique_rows}
    if len(by_id) != len(unique_rows):
        raise ValueError("Repeated training ID")
    events = surface._read_jsonl(schedule)
    dataset = surface.ReasoningDataset([by_id[e["id"]] for e in events], tokenizer, cfg)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    main, auxiliary, partition = surface._optimizers(model, cfg)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    hidden = {id(parameter) for group in main.param_groups for parameter in group["params"]}
    if len(hidden) != 224 or any(parameter.dtype != torch.float32 for parameter in parameters):
        raise ValueError("Expected 224 Spectral matrices and FP32 weights")
    indices = torch.tensor([i for i, parameter in enumerate(parameters) if id(parameter) in hidden], device=device)
    with torch.no_grad():
        initial = [parameter.detach().clone() for parameter in parameters]
        previous = [torch.empty_like(parameter) for parameter in parameters]
    main_scheduler = surface._scheduler(main, 48, HORIZON)
    aux_scheduler = surface._scheduler(auxiliary, 48, HORIZON)

    resume = out / "resume.pt"
    state = torch.load(resume, map_location="cpu", weights_only=False) if resume.is_file() else None
    start = 0
    path_norm = 0.
    if state is not None:
        if state["recipe_sha256"] != key:
            raise ValueError("Resume state recipe hash mismatch")
        start = state["step"]
        path_norm = state["cumulative_path_norm"]
        model.load_state_dict(state["model"], strict=True)
        main.load_state_dict(state["main_optimizer"])
        auxiliary.load_state_dict(state["aux_optimizer"])
        main_scheduler.load_state_dict(state["main_scheduler"])
        aux_scheduler.load_state_dict(state["aux_scheduler"])
        surface._restore_rng(state["rng"])
    recovery = out / "recovery" / str(time.time_ns())
    metrics_path = out / "metrics.jsonl"
    committed = recover_jsonl(metrics_path, start, recovery)
    if [json.loads(line)["step"] for line in committed] != list(range(1, start + 1)):
        raise ValueError("Training metrics have missing or duplicate completed steps")
    ledger_path = out / "actual_consumption.jsonl"
    recover_jsonl(ledger_path, start * (GLOBAL_BATCH // MICROBATCH + 1), recovery)
    if start == 0:
        ledger_path.unlink(missing_ok=True)
    for folder in out.glob("step-*"):
        if int(folder.name.removeprefix("step-")) > start:
            recovery.mkdir(parents=True, exist_ok=True)
            os.replace(folder, recovery / folder.name)
    model.train()
    optimizer_groups = (main.param_groups[0], auxiliary.param_groups[0])
    with closing(EventLedger(ledger_path, events, resume_cursor=start * GLOBAL_BATCH)) as ledger,             metrics_path.open("a", encoding="utf-8") as metrics:
        if state is not None and state["actual_consumption_sha256"] != ledger.receipt()["actual_stream_sha256"]:
            raise ValueError("Restored checkpoint and consumed schedule disagree")
        del state
        for step in range(start + 1, final_step + 1):
            wall = time.perf_counter()
            main.zero_grad(set_to_none=True)
            auxiliary.zero_grad(set_to_none=True)
            loss_value = 0.
            target_tokens = 0
            cursor = (step - 1) * GLOBAL_BATCH
            accumulation = GLOBAL_BATCH // MICROBATCH
            for offset in range(cursor, cursor + GLOBAL_BATCH, MICROBATCH):
                batch = surface._collate([dataset[i] for i in range(offset, offset + MICROBATCH)], pad)
                inputs = {k: v.to(device) for k, v in batch.items() if k != "meta"}
                logits = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False).logits
                loss = surface.causal_target_loss(logits, inputs["labels"])
                (loss / accumulation).backward()
                ledger.consume(batch["meta"], step)
                loss_value += loss.detach().item() / accumulation
                target_tokens += inputs["labels"].ne(-100).sum().item()
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, cfg.gradient_clip).item()
            if not math.isfinite(grad_norm) or not math.isfinite(loss_value):
                raise FloatingPointError(f"Non-finite loss or gradient norm at step {step}")
            lr_main, lr_aux = [group["lr"] for group in optimizer_groups]
            with torch.no_grad():
                torch._foreach_copy_(previous, parameters)
            main.step()
            auxiliary.step()
            main_scheduler.step()
            aux_scheduler.step()
            update_norm, hidden_update = displacement(parameters, previous, indices)
            cumulative, hidden_cumulative = displacement(parameters, initial, indices)
            path_norm += update_norm
            if not all(map(math.isfinite, (update_norm, hidden_update, cumulative, hidden_cumulative, path_norm))):
                raise FloatingPointError(f"Non-finite actual displacement at step {step}")
            ledger.commit(step)
            row = {
                "step": step, "train_loss": loss_value, "main_lr": lr_main, "aux_lr": lr_aux,
                "grad_norm": grad_norm, "clip_applied": grad_norm > cfg.gradient_clip, "target_tokens": target_tokens,
                "update_norm": update_norm, "cumulative_displacement_norm": cumulative,
                "cumulative_path_norm": path_norm, "hidden_update_norm": hidden_update,
                "hidden_cumulative_displacement_norm": hidden_cumulative, "seconds": time.perf_counter() - wall,
            }
            line = json.dumps(row, allow_nan=False)
            metrics.write(line + "\n")
            metrics.flush()
            print(line, flush=True)
            if step in nodes:
                save_weights(out / f"step-{step:04d}", model, base, step)
            if step in nodes or step % 20 == 0:
                payload = {
                    "recipe_sha256": key, "step": step, "model": surface._to_cpu(model.state_dict()),
                    "main_optimizer": surface._to_cpu(main.state_dict()),
                    "aux_optimizer": surface._to_cpu(auxiliary.state_dict()),
                    "main_scheduler": main_scheduler.state_dict(), "aux_scheduler": aux_scheduler.state_dict(),
                    "rng": surface._rng_state(), "cumulative_path_norm": path_norm,
                    "actual_consumption_sha256": ledger.receipt()["actual_stream_sha256"],
                }
                atomic_write(resume, lambda p: torch.save(payload, p))
                del payload
        consumption = ledger.receipt()
    if consumption["committed_events"] != final_step * GLOBAL_BATCH:
        raise ValueError("Run did not consume its registered update budget")
    checks = [json.loads((out / f"step-{step:04d}" / "checkpoint.json").read_text()) for step in nodes]
    dump(complete, {
        "status": "pass", "arm": out.name, "recipe_sha256": key, "recipe": cfg_data,
        "dataset_contract": contract, "actual_consumption": consumption, "partition": partition,
        "checkpoints": checks, "gpu": torch.cuda.get_device_name(device), "torch_cuda": torch.version.cuda,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rotation", required=True, type=int, choices=(0, 2))
    parser.add_argument("--power", required=True, type=float, choices=POWERS)
    parser.add_argument("--lr", required=True, type=float, choices=tuple(LR_LABELS))
    parser.add_argument("--smoke-steps", type=int, choices=(1, 2, 4))
    args = parser.parse_args()
    run_cell(args.out.resolve(), args.rotation, args.power, args.lr, args.smoke_steps)


if __name__ == "__main__":
    main()
