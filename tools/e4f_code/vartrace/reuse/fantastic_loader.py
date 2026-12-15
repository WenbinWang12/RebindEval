"""Local-only E0 loading and numerical preflight for the Fantastic Llama pair.

No optimizer step, task training, or provenance approval is performed here.
The original native attention/MLP parameterization is retained unchanged.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping

from .protocol import canonical_sha256


ARCHITECTURE_FIELDS = (
    "model_type", "hidden_size", "intermediate_size", "num_hidden_layers",
    "num_attention_heads", "num_key_value_heads", "vocab_size",
    "max_position_embeddings", "hidden_act", "rms_norm_eps", "rope_theta",
    "rope_scaling", "tie_word_embeddings", "attention_bias", "mlp_bias",
    "attention_dropout", "bos_token_id", "eos_token_id",
)
HIDDEN_SUFFIXES = (
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
    "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)
SMOKE_TEXTS = (
    "Building cedar has a green ball in the north room. The corridor connects two rooms.",
    "Building willow has a blue key in the south room.",
)


def architecture_signature(config: Mapping[str, Any]) -> dict[str, Any]:
    """Reject incomplete dimensions; retain every functional Llama config field."""
    if config.get("model_type") != "llama":
        raise ValueError("Fantastic adapter requires native model_type=llama")
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers",
                "num_attention_heads", "num_key_value_heads", "vocab_size",
                "max_position_embeddings"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"missing or invalid Llama dimension: {key}")
    if config["hidden_size"] % config["num_attention_heads"]:
        raise ValueError("hidden_size must divide evenly into attention heads")
    if config["num_attention_heads"] % config["num_key_value_heads"]:
        raise ValueError("query heads must divide evenly into key/value groups")
    fields = {key: config.get(key) for key in ARCHITECTURE_FIELDS}
    # Include explicit head_dim when the current transformers config uses it.
    fields["head_dim"] = config.get("head_dim", config["hidden_size"] // config["num_attention_heads"])
    return fields


def tokenizer_signature(tokenizer: Any) -> dict[str, Any]:
    if not tokenizer.is_fast:
        raise ValueError("E0 requires the native fast tokenizer, including offset support")
    vocab = tokenizer.get_vocab()
    if not vocab or any(type(value) is not int or value < 0 for value in vocab.values()):
        raise ValueError("invalid tokenizer vocabulary mapping")
    if len(set(vocab.values())) != len(vocab):
        raise ValueError("tokenizer mapping contains duplicate ids")
    if tokenizer.eos_token_id is None:
        raise ValueError("explicit EOS token is required")
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    return {
        "tokenizer_class": tokenizer.__class__.__name__,
        "vocab_size": len(tokenizer), "max_token_id": max(vocab.values()),
        "vocab_mapping_sha256": canonical_sha256(vocab),
        "backend_sha256": canonical_sha256(backend),
        "bos_token_id": tokenizer.bos_token_id, "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id, "unk_token_id": tokenizer.unk_token_id,
        "special_tokens_map": tokenizer.special_tokens_map,
        "padding_side": tokenizer.padding_side,
        "truncation_side": tokenizer.truncation_side,
    }


def compare_loaded_pair(
    left: Mapping[str, Any], right: Mapping[str, Any], *,
    normalize_padding_eos: bool = False,
) -> dict[str, Any]:
    """Compare native tokenizers, optionally accepting only pad-to-EOS drift.

    Native tokenizer evidence is never erased: when the explicit runtime
    policy is enabled, ``native_tokenizer_compatible`` remains false while
    ``runtime_tokenizer_compatible`` becomes true.  No other tokenizer field
    is normalized.
    """
    missing, mismatches, tokenizer_mismatches = [], [], []
    for group in ("architecture", "tokenizer"):
        if not left.get(group) or not right.get(group):
            missing.append(group)
        else:
            for field in sorted(set(left[group]) | set(right[group])):
                if left[group].get(field) != right[group].get(field):
                    (tokenizer_mismatches if group == "tokenizer" else mismatches).append(f"{group}.{field}")
    if missing or mismatches:
        raise ValueError(f"source pair incompatible: missing={missing}, mismatches={mismatches}")

    native_left = left["tokenizer"]
    native_right = right["tokenizer"]
    native_compatible = not tokenizer_mismatches
    if native_compatible:
        runtime = {"compatible": True, "normalization_applied": False,
                   "policy": "native_tokenizer_mapping"}
    else:
        allowed = {"tokenizer.pad_token_id", "tokenizer.special_tokens_map"}
        eos_left, eos_right = native_left.get("eos_token_id"), native_right.get("eos_token_id")
        pad_left, pad_right = native_left.get("pad_token_id"), native_right.get("pad_token_id")
        left_special = dict(native_left.get("special_tokens_map") or {})
        right_special = dict(native_right.get("special_tokens_map") or {})
        left_special.pop("pad_token", None)
        right_special.pop("pad_token", None)
        padding_only = (
            set(tokenizer_mismatches).issubset(allowed)
            and eos_left is not None and eos_left == eos_right
            and pad_left in (None, eos_left) and pad_right in (None, eos_right)
            and left_special == right_special
        )
        if not (normalize_padding_eos and padding_only):
            raise ValueError(
                "source pair incompatible: native tokenizer mismatch; "
                f"mismatches={tokenizer_mismatches}; "
                "pass normalize_padding_eos=True only for pad-to-EOS drift"
            )
        runtime = {
            "compatible": True, "normalization_applied": True,
            "policy": "runtime_pad_token_id=eos_token_id",
            "eos_token_id": eos_left, "native_pad_token_ids": [pad_left, pad_right],
            "runtime_pad_token_id": eos_left,
            "native_mismatch_fields": tokenizer_mismatches,
            "native_special_tokens_map": [native_left.get("special_tokens_map"), native_right.get("special_tokens_map")],
        }
    return {"architecture_compatible": True,
            "native_tokenizer_compatible": native_compatible,
            "runtime_tokenizer_compatible": runtime["compatible"],
            "runtime_padding_policy": runtime,
            "provenance_budget_recipe_verified": False,
            "scope": "loaded architecture and tokenizer; provenance remains pending"}


def partition_llama_parameters(model: Any) -> tuple[list[Any], list[Any], dict[str, Any]]:
    """Exact native Llama Q/K/V/O and gated-MLP matrices form the Muon group."""
    layers = int(model.config.num_hidden_layers)
    expected = {f"model.layers.{layer}.{suffix}" for layer in range(layers) for suffix in HIDDEN_SUFFIXES}
    hidden, auxiliary, rows, seen = [], [], [], set()
    actual_hidden = set()
    total = list(model.parameters())
    for name, param in model.named_parameters():
        if id(param) in seen:
            raise ValueError("named_parameters did not deduplicate shared parameter storage")
        seen.add(id(param))
        if not param.requires_grad:
            raise ValueError(f"unexpected frozen source parameter: {name}")
        if name in expected:
            if param.ndim != 2:
                raise ValueError(f"hidden projection is not a matrix: {name}")
            hidden.append(param)
            actual_hidden.add(name)
            group = "muon_hidden"
        else:
            if name.startswith("model.layers.") and param.ndim == 2:
                raise ValueError(f"unrecognized hidden matrix: {name}")
            auxiliary.append(param)
            group = "auxiliary_adamw"
        rows.append({"name": name, "shape": list(param.shape), "numel": int(param.numel()),
                     "dtype": str(param.dtype), "group": group})
    if expected != actual_hidden:
        raise ValueError(f"missing native Llama matrices: {sorted(expected - actual_hidden)}")
    if seen != {id(param) for param in total}:
        raise ValueError("parameter groups fail complete unique parameter coverage")
    layer = layers // 2 - 1
    if layer < 0:
        raise ValueError("predeclared middle-layer mechanism probe requires at least two layers")
    probe = f"model.layers.{layer}.mlp.down_proj.weight"
    return hidden, auxiliary, {
        "parameterization": "native_llama_separate_q_k_v_gated_mlp",
        "qkv_transformation_applied": False,
        "total_parameter_count": sum(row["numel"] for row in rows),
        "hidden_parameter_count": sum(param.numel() for param in hidden),
        "auxiliary_parameter_count": sum(param.numel() for param in auxiliary),
        "hidden_matrix_count": len(hidden), "auxiliary_tensor_count": len(auxiliary),
        "unique_coverage_pass": True, "probe_parameter": probe,
        "probe_shape": next(row["shape"] for row in rows if row["name"] == probe),
        "parameters": rows,
    }


def _tensor_sha(tensor: Any) -> str:
    # Raw bytes work for bf16 too; numpy has no portable native bf16 dtype.
    raw = tensor.detach().cpu().contiguous().view(-1).view(__import__("torch").uint8)
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_file_manifest(snapshot: str | Path) -> dict[str, Any]:
    """Hash the exact local files used for E0 provenance.

    Weight files are aggregated in lexical order; tokenizer files are treated
    as one mapping artifact.  This intentionally does not infer a Hub revision
    from directory names.
    """
    path = Path(snapshot).resolve(strict=True)
    config_path = path / "config.json"
    if not config_path.is_file():
        raise ValueError("local snapshot is missing config.json")
    weight_paths = sorted(path.glob("*.safetensors"))
    if not weight_paths:
        raise ValueError("E0 requires safetensors weights in the local snapshot")
    tokenizer_names = {
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "added_tokens.json", "vocab.json", "merges.txt", "tokenizer.model",
    }
    tokenizer_paths = sorted(p for p in path.iterdir() if p.name in tokenizer_names and p.is_file())
    if not tokenizer_paths:
        raise ValueError("local snapshot is missing native tokenizer files")

    def aggregate(paths: list[Path]) -> str:
        digest = hashlib.sha256()
        for item in paths:
            digest.update(item.name.encode("utf-8")); digest.update(b"\0")
            digest.update(_file_sha256(item).encode("ascii")); digest.update(b"\n")
        return digest.hexdigest()

    return {
        "weights_sha256": aggregate(weight_paths),
        "config_sha256": _file_sha256(config_path),
        "tokenizer_sha256": aggregate(tokenizer_paths),
        "weights_files": [item.name for item in weight_paths],
        "tokenizer_files": [item.name for item in tokenizer_paths],
        "file_count": 1 + len(weight_paths) + len(tokenizer_paths),
    }


def _model_sha(model: Any, *, gradients: bool = False) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        tensor = parameter.grad if gradients else parameter
        digest.update(name.encode("utf-8"))
        if tensor is None:
            digest.update(b":none\n")
        else:
            digest.update(str(tuple(tensor.shape)).encode("ascii"))
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(_tensor_sha(tensor).encode("ascii"))
    return digest.hexdigest()


def deterministic_batch_smoke(
    model: Any, tokenizer: Any, *, device: str,
    normalize_padding_eos: bool = False,
) -> dict[str, Any]:
    """Same batch twice, all-parameter gradients hashed; no parameter updates."""
    import torch
    import torch.nn.functional as F

    encoded = [tokenizer(text, add_special_tokens=False, return_offsets_mapping=True) for text in SMOKE_TEXTS]
    sequences = [entry["input_ids"] + [tokenizer.eos_token_id] for entry in encoded]
    if any(len(row) < 2 or len(row) > model.config.max_position_embeddings for row in sequences):
        raise ValueError("smoke text cannot be represented without truncation")
    # Never modify native tokenizer vocabulary, pad id, or checkpoint embeddings.
    if normalize_padding_eos:
        if tokenizer.eos_token_id is None:
            raise ValueError("runtime pad-to-EOS policy requires an EOS token")
        padding_id = tokenizer.eos_token_id
    else:
        padding_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    width = max(map(len, sequences))
    input_ids = torch.full((len(sequences), width), padding_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros_like(input_ids)
    labels = torch.full_like(input_ids, -100)
    for index, values in enumerate(sequences):
        input_ids[index, :len(values)] = torch.tensor(values, device=device)
        attention_mask[index, :len(values)] = 1
        labels[index, 1:len(values)] = input_ids[index, 1:len(values)]
    if labels.eq(-100).logical_not().sum().item() != sum(len(row) - 1 for row in sequences):
        raise ValueError("causal label/attention contract failed")

    model.eval()
    before = _model_sha(model)
    passes = []
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
        shifted = F.cross_entropy(outputs.logits[:, :-1].float().reshape(-1, outputs.logits.shape[-1]),
                                  labels[:, 1:].reshape(-1), reduction="none", ignore_index=-100)
        shifted = shifted.reshape(labels.shape[0], -1)
        mask = labels[:, 1:].ne(-100)
        # Production CPT uses per-record means; HF's token mean is checked separately.
        record_mean_loss = (shifted.sum(1) / mask.sum(1)).mean()
        token_mean_loss = shifted.sum() / mask.sum()
        if not torch.isfinite(record_mean_loss) or not torch.isfinite(outputs.loss):
            raise ValueError("non-finite source forward loss")
        if not torch.allclose(outputs.loss.float(), token_mean_loss, atol=1e-5, rtol=1e-5):
            raise ValueError("native causal label shift disagrees with explicit token-mean loss")
        record_mean_loss.backward()
        grad_norm_squared = 0.0
        missing_gradients = []
        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                missing_gradients.append(name)
            elif not torch.isfinite(parameter.grad).all():
                raise ValueError(f"non-finite source gradient: {name}")
            else:
                grad_norm_squared += float(parameter.grad.double().square().sum().item())
        if missing_gradients:
            raise ValueError(f"source backward leaves gradients missing: {missing_gradients}")
        passes.append({"loss_record_mean": float(record_mean_loss.item()),
                       "loss_token_mean": float(token_mean_loss.item()),
                       "logits_sha256": _tensor_sha(outputs.logits),
                       "gradients_sha256": _model_sha(model, gradients=True),
                       "gradient_l2_norm": math.sqrt(grad_norm_squared)})
        del outputs, shifted, record_mean_loss, token_mean_loss
    if passes[0] != passes[1]:
        raise ValueError("deterministic repeated forward/backward differs")
    after = _model_sha(model)
    if before != after:
        raise ValueError("source preflight modified model parameters")
    model.zero_grad(set_to_none=True)
    return {"status": "pass", "scope": "one batch repeated twice; no optimizer or state update",
            "optimizer_updates": 0, "parameter_sha256": before,
            "parameters_unchanged": True, "deterministic_forward_backward": True,
            "padding_id_used": padding_id, "native_pad_token_id": tokenizer.pad_token_id,
            "runtime_padding_policy": "pad_token_id=eos_token_id" if normalize_padding_eos else "native_pad_or_eos_fallback",
            "native_tokenizer_modified": False,
            "supervision": "full document next-token prediction including appended EOS; first/pad labels ignored",
            "batch": {"texts": list(SMOKE_TEXTS), "offsets": [row["offset_mapping"] for row in encoded],
                      "input_ids": input_ids.cpu().tolist(), "attention_mask": attention_mask.cpu().tolist(),
                      "labels": labels.cpu().tolist(), "supervised_tokens": int(mask.sum().item())},
            "passes": passes}


def inspect_source(
    snapshot: str | Path, *, device: str = "cpu", dtype: str = "float32",
    normalize_padding_eos: bool = False,
) -> dict[str, Any]:
    """Only local files and safetensors are accepted; remote code is disabled."""
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    path = Path(snapshot).resolve(strict=True)
    if not path.is_dir():
        raise ValueError("snapshot must be a local checkpoint directory")
    files = snapshot_file_manifest(path)
    config = AutoConfig.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    architecture = architecture_signature(config.to_dict())
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False, use_fast=True)
    tok_signature = tokenizer_signature(tokenizer)
    started = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        str(path), config=config, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, torch_dtype=getattr(torch, dtype), attn_implementation="eager",
    ).to(device)
    if tok_signature["max_token_id"] >= model.get_input_embeddings().num_embeddings:
        raise ValueError("native tokenizer IDs exceed checkpoint input embeddings")
    if model.get_input_embeddings().num_embeddings != config.vocab_size:
        raise ValueError("config vocabulary differs from loaded input embeddings")
    _, _, partition = partition_llama_parameters(model)
    smoke = deterministic_batch_smoke(model, tokenizer, device=device,
                                      normalize_padding_eos=normalize_padding_eos)
    report = {
        "snapshot": str(path), "status": "loaded_and_numerically_checked",
        "file_manifest": files,
        "architecture": architecture, "tokenizer": tok_signature,
        "partition": partition, "numerical_smoke": smoke,
        "elapsed_seconds": time.monotonic() - started,
        "software": {"torch": torch.__version__, "transformers": transformers.__version__},
        "device": device, "dtype": dtype,
        "attention_implementation": "eager", "trust_remote_code": False,
        "local_files_only": True, "weight_format": "safetensors",
        "runtime_padding_normalization_requested": normalize_padding_eos,
        "model_training": False, "backward_executed": True,
        "scientific_training": False,
    }
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adamw-snapshot", required=True)
    parser.add_argument("--muon-snapshot", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument(
        "--normalize-padding-eos", action="store_true",
        help="Explicitly normalize runtime batch padding to each tokenizer's EOS. "
             "Native tokenizer mismatches remain recorded and provenance stays pending.",
    )
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema": "pgm-v2-fantastic-local-preflight-v1", "status": "running",
        "model_training": False, "optimizer_updates": 0, "sources": {},
        "runtime_padding_normalization_requested": args.normalize_padding_eos,
        "gates": {"source_pair_load_pass": False, "source_model_forward_backward_pass": False,
                  "native_tokenizer_compatible": False, "runtime_tokenizer_compatible": False,
                  "source_provenance_approved": False, "pgm_tokenized_task_pass": False,
                  "cpt_training_ready": False, "sft_training_ready": False},
    }
    try:
        for name, path in (("adamw", args.adamw_snapshot), ("muon", args.muon_snapshot)):
            report["sources"][name] = inspect_source(
                path, device=args.device, dtype=args.dtype,
                normalize_padding_eos=args.normalize_padding_eos,
            )
            output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        report["pair_compatibility"] = compare_loaded_pair(
            report["sources"]["adamw"], report["sources"]["muon"],
            normalize_padding_eos=args.normalize_padding_eos,
        )
        report["gates"]["source_pair_load_pass"] = True
        report["gates"]["source_model_forward_backward_pass"] = True
        report["gates"]["native_tokenizer_compatible"] = report["pair_compatibility"]["native_tokenizer_compatible"]
        report["gates"]["runtime_tokenizer_compatible"] = report["pair_compatibility"]["runtime_tokenizer_compatible"]
        report["status"] = "pass_scoped_source_preflight"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
