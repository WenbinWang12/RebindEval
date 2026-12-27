"""Score every saved VarTrace LR-control checkpoint on the fixed M, G1 and G2 probes."""

import argparse
import fcntl
import statistics
from pathlib import Path

from . import delta, panel, report, score, sources


STEPS = (20, 30, 45, 70, 100, 150, 220, 320, 460, 682)
SIZES = {"M": 256, "G1": 256, "G2": 768}
BASE_GROUP = "300m-adamw"
BASE_REVISION = "bbaf9e556f0bada88639104d6bda6aa5583f188f"


def device_fp32():
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("This worker requires exactly one visible CUDA GPU")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda:0")


def checked_base():
    folder, receipt = sources.stage(BASE_GROUP, "base")
    if (receipt["repo"], receipt["revision"]) != ("OptimizerStudy/adamw_300m_4", BASE_REVISION):
        raise ValueError("Wrong pinned 300M AdamW base")
    return folder, receipt


def load_fp32(folder, device):
    import torch
    from transformers import AutoModelForCausalLM

    model, info = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, torch_dtype=torch.float32, attn_implementation="eager",
        use_safetensors=True, output_loading_info=True,
    )
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Checkpoint did not load strictly: {info}")
    if model.config.model_type != "llama" or any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Expected an FP32 native Llama")
    return model.to(device).eval()


def gold_losses(model, tokenizer, rows, batch):
    """Match the prior equal-fit loss: target with EOS, uniform weight per item."""
    import torch

    context = min(2048, model.config.max_position_embeddings)
    encoded = [delta._encode(tokenizer, row, context) for row in rows]
    results = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch):
            chunk = encoded[start:start + batch]
            width = max(len(tokens) for tokens, _ in chunk)
            input_ids = torch.tensor(
                [tokens + [tokenizer.eos_token_id] * (width - len(tokens)) for tokens, _ in chunk],
                device=model.device,
            )
            positions = [(i, j) for i, (tokens, first) in enumerate(chunk) for j in range(first, len(tokens))]
            items, target = torch.tensor(positions, device=model.device).unbind(1)
            # Causal attention keeps right padding outside the context of each selected target.
            states = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            logits = model.lm_head(states[items, target - 1]).float()
            losses = torch.nn.functional.cross_entropy(
                logits, input_ids[items, target], reduction="none"
            ).tolist()
            offset = 0
            for tokens, first in chunk:
                count = len(tokens) - first
                total = statistics.fsum(losses[offset:offset + count])
                results.append(dict(gold_nll=total / count, nll_sum=total, target_tokens=count))
                offset += count
            if offset != len(losses):
                raise ValueError("M gold NLL token attribution mismatch")
    return results


def panel_identity(rows):
    return [(row["id"], row["family_id"], row["parent_id"]) for row in rows]


def checkpoint_digest(folder, step):
    digest = sources.sha(folder / "model.safetensors")
    receipt = report.load(folder / "checkpoint.json")
    if (receipt.get("step"), receipt.get("sha256"), receipt.get("dtype")) != (step, digest, "float32"):
        raise ValueError(f"Checkpoint receipt mismatch at {folder}")
    return digest


def evaluate(out, arm=None, steps=None, generation_batch=64, nll_batch=8, smoke=False):
    from transformers import AutoTokenizer
    import torch
    import transformers

    if not 1 <= generation_batch <= 128 or not 1 <= nll_batch <= 32:
        raise ValueError("Use positive batches of at most 128 for generation and 32 for NLL")
    device = device_fp32()
    base, receipt = checked_base()
    data = out / "vt"
    panel.validate(data)
    probes = {name: list(panel.rows(data / f"probe_{name}.jsonl")) for name in SIZES}
    for name, rows in probes.items():
        if len(rows) != SIZES[name] or len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"Unexpected size or duplicate IDs in {name}")
    identities = {name: panel_identity(rows) for name, rows in probes.items()}
    delta._validate_anchors(probes["M"])
    tokenizer = AutoTokenizer.from_pretrained(base, use_fast=True, local_files_only=True)
    if not tokenizer.is_fast or tokenizer.eos_token_id is None:
        raise ValueError("Expected the pinned native fast tokenizer with EOS")
    if arm is None:
        eval_dir = out / "baseline_eval"
        checkpoints = [(0, base)]
    else:
        if Path(arm).name != arm:
            raise ValueError(f"Invalid arm name {arm!r}")
        run_dir = out / ("smoke" if smoke else "arms") / arm
        eval_dir = run_dir / "eval"
        checkpoints = [(step, run_dir / f"step-{step:04d}") for step in (steps or STEPS)]
    eval_dir.mkdir(parents=True, exist_ok=True)

    with (eval_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for step, folder in checkpoints:
            dest = eval_dir / f"step-{step:04d}.json.gz"
            checkpoint_sha = (
                receipt["sha256"]["model.safetensors"] if step == 0
                else checkpoint_digest(folder, step)
            )
            provenance = dict(arm=arm or "base", step=step, checkpoint_sha256=checkpoint_sha,
                              generation_batch=generation_batch, nll_batch=nll_batch)
            if dest.is_file():
                old = report.load(dest)
                if any(old.get(key) != val for key, val in provenance.items()) or any(
                    panel_identity(old["panels"][name]) != identity
                    for name, identity in identities.items()
                ):
                    raise ValueError(f"Incompatible evaluation already exists at {dest}")
                print(f"{arm or 'base'} step {step} evaluation already complete", flush=True)
                continue

            model = load_fp32(folder, device)
            try:
                nll = gold_losses(model, tokenizer, probes["M"], nll_batch)
                generations = score.generation(model, tokenizer, data, generation_batch)
            finally:
                del model
                torch.cuda.empty_cache()
            for name, rows in generations.items():
                if panel_identity(rows) != identities[name]:
                    raise ValueError(f"Evaluation changed identities or order for {name}")
            for record, loss in zip(generations["M"], nll, strict=True):
                record.update(loss)
            result = dict(
                **provenance, panels=generations, base_receipt=receipt,
                m_gold_nll=statistics.fmean(rec["gold_nll"] for rec in nll),
                evaluation=dict(dtype="float32", tf32=False, attention="eager", max_new_tokens=256,
                                torch=str(torch.__version__), transformers=transformers.__version__),
            )
            report.save(dest, result)
            print(f"{arm or 'base'} step {step} evaluated, M gold NLL {result['m_gold_nll']:.8g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--arm")
    target.add_argument("--baseline", action="store_true")
    parser.add_argument("--steps", type=int, nargs="+", help="Evaluate specific saved steps, for smoke or resume")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--generation-batch", type=int, default=64)
    parser.add_argument("--nll-batch", type=int, default=8)
    args = parser.parse_args()
    if args.steps and (args.baseline or any(step < 1 for step in args.steps)):
        parser.error("--steps selects positive checkpoint steps for --arm")
    if args.smoke and not args.steps:
        parser.error("--smoke requires explicit --steps")
    evaluate(args.out.resolve(), args.arm, args.steps, args.generation_batch, args.nll_batch, args.smoke)


if __name__ == "__main__":
    main()
