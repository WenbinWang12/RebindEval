"""Standalone native-Llama reasoning SFT runner for the RR pilot.

RR-surface-v4-E4C adds --optimizer spectral (SpectralMuon: --spectral-power, --spectral-anneal-steps) and
--optimizer switch (SwitchMuonAdamW: --switch-step, --switch-adamw-lr) for the hidden matrices.

RR-surface-v4-E4 = the v4 (E1) trainer plus one option, --muon-components {all, qk, vo_ffn, vo, ffn}
(vo / ffn added for E4b): with a split, Muon updates only those hidden matrices and the other hidden matrices use AdamW at
--adamw-hidden-lr (E4a). The "all" path is the E1 trainer unchanged.

RR-surface-v4 (E1) changes relative to v3, nothing else: the development horizon is
the registered schedule length; model-only weights are saved at --weight-steps for
read-only evaluation (deleted after scoring); full checkpoints only at --save-steps;
the step-0 dev loss is always recorded; resume is refused.

The runner deliberately has no dependency on the old server package.  It loads
the local HuggingFace checkpoint and fast tokenizer, encodes each prompt and
target in one call (so BPE boundaries are preserved), masks prompt/padding
tokens, and averages causal CE per example.  Hidden Q/K/V/O and gated MLP
matrices use Muon or AdamW; all other parameters use auxiliary AdamW.

Example::

  python -m rrpilot.train_fantastic --checkpoint /cache/adam \
      --train data/train.jsonl --schedule data/schedule_balanced.jsonl \
      --dev data/dev.jsonl --test data/test.jsonl --out-dir runs/a \
      --optimizer adamw --main-lr 3e-5 --steps 960
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import functools
import hashlib
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from reuse.fantastic_loader import partition_llama_parameters, snapshot_file_manifest
from reuse.optim import MuonLM
from surface_contract import EventLedger, validate_manifest


ANSWER_LINE = re.compile(r"^\s*Answer:\s*([0-9]+)\s*\.?\s*$")
CHECKPOINT_STEPS = (0, 120, 240, 480, 720, 960)


@dataclasses.dataclass
class TrainConfig:
    checkpoint: Path
    train: Path
    dev: Path
    out_dir: Path
    test: Path | None = None
    schedule: Path | None = None
    distribution: str = "balanced"
    optimizer: str = "adamw"
    source: str = "unknown"
    global_batch_size: int = 64
    microbatch_size: int = 1
    steps: int = 960
    schedule_total_steps: int = 960
    warmup_steps: int = 48
    main_lr: float = 3e-5
    aux_lr: float = 3e-5
    weight_decay: float = 0.0
    max_context: int = 2048
    max_prompt_tokens: int = 1024
    max_target_tokens: int = 768
    save_steps: tuple[int, ...] = CHECKPOINT_STEPS
    weight_steps: tuple[int, ...] = ()
    muon_components: str = "all"
    adamw_hidden_lr: float = 0.0
    spectral_power: float = 0.0
    spectral_anneal_steps: int = 0
    switch_step: int = 0
    switch_adamw_lr: float = 0.0
    seed: int = 9201
    device: str = "auto"
    use_bf16: bool = False
    num_workers: int = 0
    generation_max_new_tokens: int = 768
    resume: Path | None = None
    wandb: bool = False
    generate_final: bool = False
    scope: str = "development"
    surface_manifest: Path | None = None
    expected_source_manifest: Path | None = None
    gradient_clip: float = 1.0
    bf16_shadow_report: Path | None = None
    matmul_precision: str = "fp32"


def canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sequence_content_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """Hash JSON records without materialising one giant canonical string."""
    digest = hashlib.sha256()
    for row in rows:
        payload = _canonical_bytes(row)
        digest.update(str(len(payload)).encode("ascii"))
        digest.update(b":")
        digest.update(payload)
        digest.update(b"\n")
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(value)
    if not rows:
        raise ValueError(f"empty JSONL dataset: {path}")
    return rows


def _validate_main_dataset_contract(train_path: Path, *, steps: int,
                                    schedule_total_steps: int,
                                    global_batch_size: int,
                                    dev_path: Path | None = None,
                                    test_path: Path | None = None,
                                    schedule_path: Path | None = None,
                                    distribution: str | None = None,
                                    checkpoint: Path | None = None) -> dict[str, Any] | None:
    """Refuse to label a development/fallback pool as an RR-v1 main run."""
    if steps != 960 or schedule_total_steps != 960 or global_batch_size != 64:
        raise ValueError("main RR-v1 runs require 960 steps, 960-step schedule and batch 64")
    root = train_path.parent
    # The hard stress pilot is a separately registered frozen protocol.
    # Its serialization adapter must verify source data, audits, tokenization,
    # schedules and selected split paths before any model is loaded.
    adapter_path = root / "adapter_manifest.json"
    if adapter_path.is_file():
        adapter = json.loads(adapter_path.read_text(encoding="utf-8"))
        if adapter.get("protocol") == "RR-v5-hard-runner-adapter-v1":
            try:
                from .hard_contract import validate_adapter
            except ImportError:
                from hard_contract import validate_adapter
            return validate_adapter(
                train_path, dev_path=dev_path, test_path=test_path,
                schedule_path=schedule_path, distribution=distribution,
                checkpoint=checkpoint, steps=steps,
                schedule_total_steps=schedule_total_steps,
                global_batch_size=global_batch_size)
    raw_manifest_path = root / "manifest.json"
    if raw_manifest_path.is_file():
        raw = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
        if raw.get("protocol") == "RR-v5-hard-fixed-official-dag":
            raise ValueError("raw hard bank requires its validated runner_adapter (prompt/target and event id)")
    catalog_path, audit_path = root / "family_catalog.json", root / "DATA_AUDIT.json"
    # The original gate accepted only the RR-v1 pilot metadata.  The frozen
    # formal bank used by R1 is RR-v2 fixed-official-dag and stores its
    # canonical manifest one directory above the runner adapter.  Validate
    # either registered contract explicitly; never fall back to development
    # scope merely because a metadata filename changed.
    if catalog_path.is_file() and audit_path.is_file():
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if catalog.get("protocol") != "RR-v1.0-pilot":
            raise ValueError("main run requires the registered RR-v1.0-pilot protocol")
        families = catalog.get("families")
        if catalog.get("quartets") != 4 or not isinstance(families, list) or len(families) != 16:
            raise ValueError("main run requires exactly four quartets and sixteen families")
        if audit.get("explicit_development_fallback") or audit.get("native_n_op_matching_disabled"):
            raise ValueError("development primitive-only fallback cannot be used for a main run")
        if audit.get("event_counts", {}).get("balanced") != 61440 or audit.get("event_counts", {}).get("longtail") != 61440:
            raise ValueError("main dataset must contain 61,440 events for both distributions")
        return
    formal_root = root.parent
    manifest_path = formal_root / "manifest.json"
    if not manifest_path.is_file():
        manifest_path = formal_root / "formal_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("main run requires a registered formal manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocol = manifest.get("protocol")
    if protocol != "RR-v2.0-fixed-official-dag":
        raise ValueError("main run requires RR-v2.0-fixed-official-dag formal data")
    if int(manifest.get("families", 0) if isinstance(manifest.get("families"), int) else len(manifest.get("families", []))) != 16:
        raise ValueError("formal main dataset requires exactly sixteen families")
    schedule_counts = manifest.get("schedule_counts", {})
    if schedule_counts.get("U") != 61440 or schedule_counts.get("L0") != 61440:
        raise ValueError("formal main dataset must contain 61,440 U and L0 events")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _init_distributed() -> tuple[int, int, int, bool]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world != 1 or rank != 0 or torch.distributed.is_initialized():
        raise ValueError("DDP is unverified and disabled; launch one process on one device")
    return 1, 0, local_rank, False


def _device(name: str, local_rank: int) -> torch.device:
    if name == "auto":
        name = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is unavailable")
    return device


def encode_example(
    row: Mapping[str, Any], tokenizer: Any, *, max_context: int,
    max_prompt_tokens: int, max_target_tokens: int,
) -> dict[str, Any]:
    """Encode prompt+target once and assign labels from native offsets.

    A crossing token may contain prompt whitespace only.  Fusing actual prompt
    content with the target is rejected because it changes the generation
    prefix.  Labels never depend on separately encoded string lengths.
    """
    prompt, target = row.get("prompt"), row.get("target")
    if not isinstance(prompt, str) or not prompt or not isinstance(target, str) or not target.strip():
        raise ValueError("each row requires non-empty string prompt and target")
    text = prompt + target
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    ids = list(enc["input_ids"])
    offsets = list(enc.get("offset_mapping") or [])
    if len(ids) != len(offsets):
        raise ValueError("fast tokenizer did not return aligned offsets")
    boundary = len(prompt)
    for start, end in offsets:
        if not (0 <= start < end <= len(text)):
            raise ValueError("native tokenizer returned invalid/empty offsets")
        if start < boundary < end and text[start:boundary].strip():
            raise ValueError("token crosses non-whitespace prompt/target boundary")
    prompt_count = sum(1 for start, end in offsets if end <= boundary)
    target_indices = [i for i, (_, end) in enumerate(offsets) if end > boundary]
    if not target_indices or target_indices[0] == 0:
        raise ValueError("target requires a nonempty independently visible prompt prefix")
    if prompt_count > max_prompt_tokens:
        raise ValueError(f"prompt exceeds max_prompt_tokens ({prompt_count}>{max_prompt_tokens}) for {row.get('id')}")
    if len(target_indices) > max_target_tokens:
        raise ValueError(f"target exceeds max_target_tokens ({len(target_indices)}>{max_target_tokens}) for {row.get('id')}")
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("native tokenizer has no eos_token_id")
    ids.append(int(eos))
    labels = [-100] * len(ids)
    for index in target_indices:
        labels[index] = ids[index]
    labels[-1] = int(eos)
    if len(ids) > max_context:
        raise ValueError(f"combined sequence exceeds max_context ({len(ids)}>{max_context}) for {row.get('id')}")
    if sum(label != -100 for label in labels) < 1:
        raise ValueError(f"row has no supervised target: {row.get('id')}")
    return {
        "input_ids": ids, "labels": labels, "prompt": prompt,
        "offsets": offsets + [(len(text), len(text))],
        "target_token_start": target_indices[0] if target_indices else len(ids) - 1,
        "prompt_token_count": prompt_count,
        "target_token_count": len(target_indices),
        "id": row.get("id"), "family_id": row.get("family_id"),
        "parent_id": row.get("parent_id"), "variant_id": row.get("variant_id"),
        "tier": row.get("tier"), "answer": row.get("answer"),
        "source": row.get("source", row.get("source_model", "unknown")),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    }


class ReasoningDataset(Dataset):
    def __init__(self, rows: Sequence[Mapping[str, Any]], tokenizer: Any, cfg: TrainConfig):
        self.rows = list(rows)
        self.tokenizer = tokenizer
        self.cfg = cfg

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return encode_example(self.rows[index], self.tokenizer,
                              max_context=self.cfg.max_context,
                              max_prompt_tokens=self.cfg.max_prompt_tokens,
                              max_target_tokens=self.cfg.max_target_tokens)


def _collate(rows: Sequence[Mapping[str, Any]], pad_token_id: int) -> dict[str, Any]:
    width = max(len(row["input_ids"]) for row in rows)
    input_ids = torch.full((len(rows), width), int(pad_token_id), dtype=torch.long)
    labels = torch.full((len(rows), width), -100, dtype=torch.long)
    attention = torch.zeros((len(rows), width), dtype=torch.long)
    for i, row in enumerate(rows):
        n = len(row["input_ids"])
        input_ids[i, :n] = torch.tensor(row["input_ids"], dtype=torch.long)
        labels[i, :n] = torch.tensor(row["labels"], dtype=torch.long)
        attention[i, :n] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention,
            "meta": list(rows)}


def _length_audit(rows: Sequence[Mapping[str, Any]], tokenizer: Any, cfg: TrainConfig) -> dict[str, Any]:
    """Tokenize every unique row before the first optimizer update."""
    lengths: list[int] = []
    prompt_tokens: list[int] = []
    target_tokens: list[int] = []
    for row in rows:
        item = encode_example(row, tokenizer, max_context=cfg.max_context,
                              max_prompt_tokens=cfg.max_prompt_tokens,
                              max_target_tokens=cfg.max_target_tokens)
        lengths.append(len(item["input_ids"]))
        prompt_tokens.append(int(item["prompt_token_count"]))
        target_tokens.append(int(item["target_token_count"]))
    return {"examples": len(rows), "max_sequence_tokens": max(lengths, default=0),
            "max_prompt_tokens": max(prompt_tokens, default=0),
            "max_target_tokens": max(target_tokens, default=0),
            "supervised_tokens": sum(value + 1 for value in target_tokens)}


def causal_target_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != labels.shape:
        raise ValueError("Expected logits[B,T,V] and labels[B,T]")
    shifted = labels[:, 1:]
    mask = shifted.ne(-100)
    counts = mask.sum(-1)
    if (counts == 0).any():
        raise ValueError("Each sequence must contain a supervised target")
    ce = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), shifted,
                         reduction="none", ignore_index=-100)
    return ((ce * mask).sum(-1) / counts).mean()


def _load_tokenizer(checkpoint: Path) -> Any:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True, use_fast=True)
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("RR Fantastic requires the native fast tokenizer")
    if tokenizer.eos_token_id is None:
        raise ValueError("RR Fantastic requires an explicit EOS token")
    return tokenizer


def _load_model(checkpoint: Path, device: torch.device, attn_implementation: str = "eager") -> torch.nn.Module:
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
    if getattr(config, "model_type", None) != "llama":
        raise ValueError(f"Fantastic runner requires native Llama, got {getattr(config, 'model_type', None)!r}")
    kwargs = dict(local_files_only=True, trust_remote_code=False, use_safetensors=True,
                  torch_dtype=torch.float32)
    try:
        model = AutoModelForCausalLM.from_pretrained(str(checkpoint), attn_implementation=attn_implementation, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(str(checkpoint), **kwargs)
    model = model.float().to(device)
    model.config.use_cache = False
    return model


_ATTN_SUFFIXES = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                  "self_attn.o_proj.weight")
_FFN_SUFFIXES = ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
MUON_COMPONENT_SUFFIXES = {
    "qk": ("self_attn.q_proj.weight", "self_attn.k_proj.weight"),
    "vo_ffn": ("self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight",
               "mlp.up_proj.weight", "mlp.down_proj.weight"),
    "vo": ("self_attn.v_proj.weight", "self_attn.o_proj.weight"),
    "ffn": ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"),
    # E4F (2026-11-21): single matrices, equal-share groups and two layer subsets. The four entries above are
    # unchanged, and for them muon_component_selected() is the former name.endswith(...) test.
    "q": ("self_attn.q_proj.weight",), "k": ("self_attn.k_proj.weight",),
    "v": ("self_attn.v_proj.weight",), "o": ("self_attn.o_proj.weight",),
    "attn": _ATTN_SUFFIXES,
    "gate": ("mlp.gate_proj.weight",), "up": ("mlp.up_proj.weight",), "down": ("mlp.down_proj.weight",),
    "attn_down": _ATTN_SUFFIXES + ("mlp.down_proj.weight",),
    "gate_up": ("mlp.gate_proj.weight", "mlp.up_proj.weight"),
    "ffn_every3": _FFN_SUFFIXES,                     # MLP matrices of layers 0, 3, 6, ...
    "even_layers": _ATTN_SUFFIXES + _FFN_SUFFIXES,   # every hidden matrix of layers 0, 2, 4, ...
}
MUON_COMPONENT_LAYER_STEP = {"ffn_every3": 3, "even_layers": 2}


def muon_component_selected(name: str, components: str) -> bool:
    """True if the hidden matrix `name` (model.layers.<L>.<suffix>) is updated by Muon under `components`."""
    if not name.endswith(MUON_COMPONENT_SUFFIXES[components]):
        return False
    step = MUON_COMPONENT_LAYER_STEP.get(components)
    return step is None or int(name.split(".")[2]) % step == 0


def _optimizers(model: torch.nn.Module, cfg: TrainConfig) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer, dict[str, Any]]:
    hidden, auxiliary, partition = partition_llama_parameters(model)
    if cfg.optimizer in ("spectral", "switch"):
        # E4c: hidden matrices use spectrum-interpolated Muon or the two-phase Muon -> AdamW schedule;
        # auxiliary parameters are unchanged. Imported here, not at module level: the evaluator's sys.path also
        # holds the pilot's regular `reuse` package, which outranks this namespace `reuse` and has no optim_e4c.
        from reuse.optim_e4c import SpectralMuon, SwitchMuonAdamW
        hidden, auxiliary, partition = partition_llama_parameters(model)
        if cfg.optimizer == "spectral":
            main = SpectralMuon(hidden, lr=cfg.main_lr, beta=.95, nesterov=True, power=cfg.spectral_power,
                                anneal_steps=cfg.spectral_anneal_steps, weight_decay=cfg.weight_decay)
        else:
            main = SwitchMuonAdamW(hidden, lr=cfg.main_lr, adamw_lr=cfg.switch_adamw_lr, switch_step=cfg.switch_step,
                                   warmup=20, beta=.95, nesterov=True, ns_steps=5, betas=(.9, .95), eps=1e-8,
                                   weight_decay=cfg.weight_decay)
        aux = torch.optim.AdamW(auxiliary, lr=cfg.aux_lr, betas=(.9, .95), eps=1e-8,
                                weight_decay=cfg.weight_decay, foreach=False)
        return main, aux, partition
    if cfg.optimizer == "muon" and cfg.muon_components != "all":
        # E4a: Muon only on the selected hidden matrices; the remaining hidden matrices join the
        # auxiliary AdamW as a second group with the source's selected AdamW LR (same betas/eps/wd
        # as the AdamW main optimizer). One scheduler factor applies to every group.
        names = {id(param): name for name, param in model.named_parameters()}
        muon_part = [p for p in hidden if muon_component_selected(names[id(p)], cfg.muon_components)]
        adamw_part = [p for p in hidden if not muon_component_selected(names[id(p)], cfg.muon_components)]
        if not muon_part or not adamw_part or len(muon_part) + len(adamw_part) != len(hidden):
            raise ValueError("component split must be a proper partition of the hidden matrices")
        main = MuonLM(muon_part, lr=cfg.main_lr, beta=.95, nesterov=True, ns_steps=5,
                      weight_decay=cfg.weight_decay)
        aux = torch.optim.AdamW([{"params": auxiliary, "lr": cfg.aux_lr},
                                 {"params": adamw_part, "lr": cfg.adamw_hidden_lr}],
                                lr=cfg.aux_lr, betas=(.9, .95), eps=1e-8,
                                weight_decay=cfg.weight_decay, foreach=False)
        return main, aux, {**partition, "muon_components": cfg.muon_components,
                           "muon_matrices": sorted(names[id(p)] for p in muon_part),
                           "adamw_hidden_matrices": sorted(names[id(p)] for p in adamw_part),
                           "muon_parameter_count": sum(p.numel() for p in muon_part),
                           "adamw_hidden_parameter_count": sum(p.numel() for p in adamw_part)}
    if cfg.optimizer == "muon":
        main = MuonLM(hidden, lr=cfg.main_lr, beta=.95, nesterov=True, ns_steps=5,
                      weight_decay=cfg.weight_decay)
    elif cfg.optimizer == "adamw":
        main = torch.optim.AdamW(hidden, lr=cfg.main_lr, betas=(.9, .95), eps=1e-8,
                                 weight_decay=cfg.weight_decay, foreach=False)
    else:
        raise ValueError("optimizer must be adamw or muon")
    aux = torch.optim.AdamW(auxiliary, lr=cfg.aux_lr, betas=(.9, .95), eps=1e-8,
                            weight_decay=cfg.weight_decay, foreach=False)
    return main, aux, partition


def _scheduler(opt: torch.optim.Optimizer, warmup: int, total: int):
    def factor(step: int) -> float:
        if step < warmup:
            return max(1e-12, float(step + 1) / max(1, warmup))
        progress = min(1.0, float(step - warmup) / max(1, total - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: Mapping[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, Mapping):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    return value


def _save_checkpoint(path: Path, *, model: torch.nn.Module, main: torch.optim.Optimizer,
                     aux: torch.optim.Optimizer, main_sched: Any, aux_sched: Any,
                     step: int, data_cursor: int, cfg: TrainConfig, partition: Mapping[str, Any],
                     recipe: Mapping[str, Any], recipe_hash: str, data_hash: str,
                     source_manifest: Mapping[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": "rr-fantastic-checkpoint-v2", "step": step,
               "data_cursor": data_cursor,
               "model": {name: _to_cpu(value) for name, value in model.state_dict().items()},
               "main_optimizer": _to_cpu(main.state_dict()),
               "aux_optimizer": _to_cpu(aux.state_dict()),
               "main_scheduler": _to_cpu(main_sched.state_dict()),
               "aux_scheduler": _to_cpu(aux_sched.state_dict()),
               "rng": _to_cpu(_rng_state()), "config": dataclasses.asdict(cfg),
               "partition": partition, "recipe": dict(recipe),
               "recipe_hash": recipe_hash, "data_hash": data_hash,
               "source_manifest": dict(source_manifest),
               "actual_consumption": cfg._active_ledger.receipt() if hasattr(cfg, "_active_ledger") else None}
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {"path": str(path), "sha256": _file_sha256(path), "step": step,
            "data_cursor": data_cursor}


def _save_weights(path: Path, *, model: torch.nn.Module, step: int, data_cursor: int, cfg: TrainConfig,
                  recipe_hash: str, data_hash: str, source_manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Model weights only (evaluation points); not resumable, deleted after evaluation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": "rr-surface-weights-v1", "step": step, "data_cursor": data_cursor,
               "model": {name: _to_cpu(value) for name, value in model.state_dict().items()},
               "recipe_hash": recipe_hash, "data_hash": data_hash,
               "source_manifest": dict(source_manifest),
               "actual_consumption": cfg._active_ledger.receipt()}
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {"path": str(path), "sha256": _file_sha256(path), "step": step,
            "data_cursor": data_cursor}


def _restore_checkpoint(path: Path, *, model: torch.nn.Module, main: torch.optim.Optimizer,
                        aux: torch.optim.Optimizer, main_sched: Any, aux_sched: Any,
                        expected_recipe: Mapping[str, Any], expected_recipe_hash: str,
                        expected_data_hash: str, expected_source_manifest: Mapping[str, Any],
                        global_batch_size: int, max_cursor: int) -> tuple[int, int]:
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # torch<2.6
        state = torch.load(path, map_location="cpu")
    if state.get("format") != "rr-fantastic-checkpoint-v2":
        raise ValueError("unsupported or incomplete Fantastic checkpoint format")
    step, cursor = int(state.get("step", -1)), int(state.get("data_cursor", -1))
    if state.get("data_hash") != expected_data_hash:
        raise ValueError("checkpoint data hash does not match the current run")
    if expected_recipe_hash != canonical_sha256({**dict(expected_recipe), "data_hash": expected_data_hash}):
        raise ValueError("current recipe hash is internally inconsistent")
    saved_recipe = state.get("recipe")
    if not isinstance(saved_recipe, Mapping):
        raise ValueError("checkpoint is missing frozen recipe metadata")
    # A 120/240-step calibration prefix may resume into the predeclared
    # 960-step horizon.  Every numerical field must match; only the requested
    # stopping step may increase on resume.
    expected_without_steps = dict(expected_recipe)
    saved_without_steps = dict(saved_recipe)
    expected_without_steps.pop("steps", None)
    saved_without_steps.pop("steps", None)
    expected_without_steps.pop("generate_final", None)
    saved_without_steps.pop("generate_final", None)
    if saved_without_steps != expected_without_steps or step < 0:
        raise ValueError("checkpoint recipe metadata does not match the current run")
    saved_hash = canonical_sha256({**dict(saved_recipe), "data_hash": expected_data_hash})
    if state.get("recipe_hash") != saved_hash:
        raise ValueError("checkpoint recipe hash is internally inconsistent")
    expected_at_saved = dict(expected_recipe)
    expected_at_saved["steps"] = saved_recipe.get("steps")
    if "generate_final" in saved_recipe:
        expected_at_saved["generate_final"] = saved_recipe["generate_final"]
    expected_at_saved_step = canonical_sha256({**expected_at_saved, "data_hash": expected_data_hash})
    if state.get("recipe_hash") != expected_at_saved_step:
        raise ValueError("checkpoint recipe is incompatible with the current run")
    saved_steps = int(saved_recipe.get("steps", -1))
    if saved_steps < 0 or step > saved_steps:
        raise ValueError("checkpoint progress exceeds the saved recipe stopping step")
    if expected_recipe.get("steps", 0) < step:
        raise ValueError("current requested steps are earlier than checkpoint progress")
    if state.get("source_manifest") != dict(expected_source_manifest):
        raise ValueError("checkpoint source manifest does not match the current checkpoint")
    if step < 0 or cursor != step * global_batch_size or cursor > max_cursor:
        raise ValueError("checkpoint step/data cursor is outside the current schedule")
    model.load_state_dict(state["model"])
    main.load_state_dict(state["main_optimizer"])
    aux.load_state_dict(state["aux_optimizer"])
    main_sched.load_state_dict(state["main_scheduler"])
    aux_sched.load_state_dict(state["aux_scheduler"])
    _restore_rng(state.get("rng", {}))
    if isinstance(state.get("actual_consumption"), Mapping):
        model._restored_surface_consumption = state["actual_consumption"]
    return step, cursor


def _stop_text(text: str, *, eos_text: str | None = None) -> tuple[str, bool]:
    if eos_text and text.endswith(eos_text):
        text = text[:-len(eos_text)]
    lines = text.splitlines()
    out: list[str] = []
    for line in lines:
        out.append(line)
        if ANSWER_LINE.fullmatch(line):
            return "\n".join(out), True
    return text, False


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, *, use_bf16: bool) -> dict[str, float]:
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items() if k != "meta"}
        with _autocast(device, use_bf16):
            output = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False)
            loss = causal_target_loss(output.logits, inputs["labels"])
        total += float(loss.item()) * len(batch["meta"])
        count += len(batch["meta"])
    model.train()
    return {"loss": total / max(1, count), "examples": float(count)}


@torch.no_grad()
def generate_predictions(model: torch.nn.Module, rows: Sequence[Mapping[str, Any]], tokenizer: Any,
                         device: torch.device, cfg: TrainConfig, *, step: int,
                         data_hash: str, recipe_hash: str) -> list[dict[str, Any]]:
    model.eval()
    output_rows: list[dict[str, Any]] = []
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    # Stop generation at the first complete Answer line.  Calling generate
    # with the full cap and trimming afterwards can expose later text to the
    # decoder and makes malformed/multiple-answer outputs ambiguous.
    try:
        from transformers import StoppingCriteria, StoppingCriteriaList
    except ImportError:
        StoppingCriteria = None
        StoppingCriteriaList = None

    for row in rows:
        prompt = str(row["prompt"])
        enc = tokenizer(prompt, add_special_tokens=False, return_tensors="pt",
                        return_offsets_mapping=True, truncation=False)
        if int(enc["input_ids"].shape[1]) > cfg.max_prompt_tokens:
            raise ValueError(f"generation prompt exceeds max_prompt_tokens for {row.get('id')}")
        if int(enc["input_ids"].shape[1]) > cfg.max_context:
            raise ValueError(f"generation prompt exceeds max_context for {row.get('id')}")
        input_ids = enc["input_ids"].to(device)
        attention = enc.get("attention_mask", torch.ones_like(enc["input_ids"])).to(device)
        stopping = None
        if StoppingCriteria is not None:
            class _AnswerStop(StoppingCriteria):
                def __init__(self, prompt_len: int):
                    self.prompt_len = prompt_len
                def __call__(self, current_ids, scores, **kwargs):
                    suffix = current_ids[0, self.prompt_len:].tolist()
                    if eos_id is not None and int(eos_id) in suffix:
                        return True
                    text_now = tokenizer.decode(suffix, skip_special_tokens=False)
                    return any(ANSWER_LINE.fullmatch(line)
                               for line in text_now.splitlines())
            stopping = StoppingCriteriaList([_AnswerStop(int(input_ids.shape[1]))])
        generated = model.generate(input_ids=input_ids, attention_mask=attention, do_sample=False,
                                   max_new_tokens=cfg.generation_max_new_tokens, eos_token_id=eos_id,
                                   pad_token_id=pad_id, use_cache=True,
                                   stopping_criteria=stopping)
        suffix_ids = generated[0, input_ids.shape[1]:].tolist()
        hit_eos = eos_id in suffix_ids
        if hit_eos:
            suffix_ids = suffix_ids[:suffix_ids.index(eos_id)]
        raw_suffix = tokenizer.decode(suffix_ids, skip_special_tokens=False)
        suffix, found_answer = _stop_text(raw_suffix)
        output_rows.append({"id": row.get("id"), "parent_id": row.get("id"),
                            "family_id": row.get("family_id"), "tier": row.get("tier"),
                            "source": row.get("source", row.get("source_model", cfg.source)),
                            "optimizer": cfg.optimizer, "distribution": cfg.distribution,
                            "data_hash": data_hash, "recipe_hash": recipe_hash, "step": step,
                            "condition": "base", "given_prefix": "",
                            "gold_answer": row.get("answer"), "generated_text": suffix,
                            "generated_text_raw": raw_suffix,
                            "generated_tokens": len(suffix_ids),
                            "hit_token_cap": not hit_eos and not found_answer,
                            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()})
    model.train()
    return output_rows


def _fit_probe_rows(rows: Sequence[Mapping[str, Any]], per_family: int = 16) -> list[Mapping[str, Any]]:
    """Deterministic train-fit probe, matching prepare.py's registered IDs."""
    by_family: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        by_family[str(row.get("family_id"))].append(row)
    selected: list[Mapping[str, Any]] = []
    for family in sorted(by_family):
        selected.extend(sorted(by_family[family], key=lambda r: str(r.get("id")))[:per_family])
    return selected


def _write_predictions(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _wandb_init(cfg: TrainConfig, recipe_hash: str, recipe: Mapping[str, Any],
                source_manifest: Mapping[str, Any], data_hash: str):
    if not cfg.wandb:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("--wandb requested but wandb is not installed") from exc
    # Read only public run selectors; never print or store credentials.
    kwargs: dict[str, Any] = {"project": os.environ.get("WANDB_PROJECT", "rr-fantastic")}
    for key in ("WANDB_ENTITY", "WANDB_RUN_ID", "WANDB_MODE", "WANDB_NAME"):
        env_key = key
        value = os.environ.get(env_key)
        if value:
            kwargs[{"WANDB_ENTITY": "entity", "WANDB_RUN_ID": "id", "WANDB_MODE": "mode", "WANDB_NAME": "name"}[env_key]] = value
    config = dict(recipe)
    config.update({"recipe_hash": recipe_hash, "data_hash": data_hash,
                   "source_manifest": dict(source_manifest)})
    return wandb.init(config=config, **kwargs)


def train(cfg: TrainConfig) -> dict[str, Any]:
    world, rank, local_rank, distributed = _init_distributed()
    # v5 scale study: --matmul-precision tf32 lets FP32 matmuls use TF32 tensor cores and pairs them with SDPA
    # attention (FP32 storage, master weights and optimizer states unchanged); fp32 is the v4 protocol exactly.
    if cfg.matmul_precision not in ("fp32", "tf32"):
        raise ValueError("matmul precision must be fp32 or tf32")
    tf32 = cfg.matmul_precision == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    attn_implementation = "sdpa" if tf32 else "eager"
    if cfg.use_bf16 or cfg.num_workers != 0:
        raise ValueError("Surface runs use FP32 storage and synchronous data consumption")
    # W&B may run offline on hosts that do not hold the API key; the run directories are synced later.
    if not cfg.wandb or os.environ.get("WANDB_MODE", "online") not in ("online", "offline"):
        raise ValueError("Surface development requires W&B (online, or offline with a later sync)")
    if cfg.generate_final:
        raise ValueError("Use separate boundary-safe surface evaluation; training generation is disabled")
    if not ((cfg.scope == "development" and cfg.steps == cfg.schedule_total_steps) or
            (cfg.scope == "smoke" and cfg.steps in (1, 2, 4))):
        raise ValueError("E1 scope permits the full registered horizon or separately labeled smoke1/2/4 only")
    if (list(cfg.weight_steps) != sorted(set(cfg.weight_steps))
            or any(s < 1 or s > cfg.schedule_total_steps for s in cfg.weight_steps)):
        raise ValueError("weight_steps must be increasing, positive and within the schedule horizon")
    if cfg.resume is not None:
        raise ValueError("E1 runs are not resumed; a failed run is rerun from B0 in a fresh directory")
    if cfg.muon_components not in ("all", *MUON_COMPONENT_SUFFIXES):
        raise ValueError("unknown Muon component set")
    if cfg.muon_components != "all" and (cfg.optimizer != "muon" or not cfg.adamw_hidden_lr > 0):
        raise ValueError("component-wise Muon requires --optimizer muon and a positive --adamw-hidden-lr")
    if cfg.muon_components == "all" and cfg.adamw_hidden_lr:
        raise ValueError("--adamw-hidden-lr is only used with a component-wise Muon split")
    if cfg.optimizer == "spectral" and not (0 <= cfg.spectral_power <= 1 and cfg.spectral_anneal_steps >= 0):
        raise ValueError("spectral Muon needs 0 <= power <= 1 and anneal_steps >= 0")
    if cfg.optimizer == "switch" and not (0 < cfg.switch_step < cfg.steps and cfg.switch_adamw_lr > 0):
        raise ValueError("switch needs 0 < switch_step < steps and a positive --switch-adamw-lr")
    if cfg.surface_manifest is None:
        raise ValueError("Surface v1 requires --surface-manifest")
    code_manifest = json.loads((Path(__file__).parent / "TRAINER_CODE_SHA256.json").read_text())
    for relative, expected in code_manifest["files"].items():
        if _file_sha256(Path(__file__).parent / relative) != expected:
            raise ValueError(f"Registered trainer code differs: {relative}")
    if cfg.expected_source_manifest is None:
        raise ValueError("Surface v1 requires --expected-source-manifest")
    source_mapping = json.loads(cfg.expected_source_manifest.read_text(encoding="utf-8-sig"))["sources"]
    expected_source = source_mapping[cfg.source]
    if cfg.checkpoint.resolve() != Path(expected_source["path"]).resolve():
        raise ValueError("Source label differs from registered B0 path")
    source_verified_before_load = snapshot_file_manifest(cfg.checkpoint)
    if source_verified_before_load != expected_source["file_manifest"]:
        raise ValueError("Source B0 weights/config/tokenizer SHA differs from registration")
    _seed_everything(cfg.seed + rank)
    if cfg.out_dir.exists() and any(cfg.out_dir.iterdir()) and cfg.resume is None:
        raise FileExistsError(f"refusing to overwrite non-empty run directory: {cfg.out_dir}")
    if cfg.global_batch_size % (cfg.microbatch_size * world) != 0:
        raise ValueError("global_batch_size must divide evenly across microbatch_size * world_size")
    if cfg.microbatch_size <= 0 or cfg.global_batch_size <= 0:
        raise ValueError("batch sizes must be positive")
    if cfg.steps <= 0 or cfg.schedule_total_steps <= 0 or cfg.steps > cfg.schedule_total_steps:
        raise ValueError("steps must be positive and no greater than schedule_total_steps")
    if cfg.warmup_steps < 0 or cfg.warmup_steps > cfg.schedule_total_steps:
        raise ValueError("warmup_steps must lie within schedule_total_steps")
    if cfg.gradient_clip <= 0:
        raise ValueError("gradient_clip must be positive")
    dataset_contract = validate_manifest(
        cfg.surface_manifest, train=cfg.train, dev=cfg.dev, schedule=cfg.schedule,
        distribution=cfg.distribution, steps=cfg.steps,
        schedule_total_steps=cfg.schedule_total_steps, global_batch_size=cfg.global_batch_size)
    device = _device(cfg.device, local_rank)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    tokenizer = _load_tokenizer(cfg.checkpoint)
    model = _load_model(cfg.checkpoint, device, attn_implementation)
    model_limit = int(getattr(model.config, "max_position_embeddings", cfg.max_context))
    if cfg.max_context > model_limit:
        raise ValueError(f"max_context {cfg.max_context} exceeds checkpoint limit {model_limit}")
    if int(model.get_input_embeddings().weight.shape[0]) != len(tokenizer):
        raise ValueError("native tokenizer vocabulary differs from model input embeddings")
    # Hash the exact local artifacts used by this run; snapshot_file_manifest
    # rejects guessed Hub revisions and non-safetensors source directories.
    source_manifest = snapshot_file_manifest(cfg.checkpoint)
    train_rows = _read_jsonl(cfg.train)
    if len({str(row.get("id")) for row in train_rows}) != len(train_rows):
        raise ValueError("duplicate train ids are not allowed")
    source_train_rows = list(train_rows)
    events: list[dict[str, Any]] = []
    by_id = {str(row.get("id")): row for row in train_rows}
    if cfg.schedule:
        events = _read_jsonl(cfg.schedule)
        expected_events = cfg.steps * cfg.global_batch_size
        if len(events) < expected_events:
            raise ValueError(f"schedule length {len(events)} < steps*global_batch_size {expected_events}")
        if cfg.steps == cfg.schedule_total_steps and len(events) != expected_events:
            raise ValueError(f"full schedule length {len(events)} != steps*global_batch_size {expected_events}")
        train_rows = []
        for event in events:
            key = str(event.get("id"))
            if key not in by_id:
                raise ValueError(f"schedule references unknown train id {key}")
            row = by_id[key]
            for field in ("family_id", "tier"):
                if field not in event or field not in row:
                    raise ValueError(f"schedule/row is missing required {field} for {key}")
                if event[field] != row[field]:
                    raise ValueError(f"schedule {field} mismatch for {key}")
            train_rows.append(by_id[key])
    dev_rows = _read_jsonl(cfg.dev)
    test_rows = _read_jsonl(cfg.test) if cfg.test else dev_rows
    expected_events = cfg.steps * cfg.global_batch_size
    if not cfg.schedule and len(train_rows) < expected_events:
        raise ValueError(f"training rows {len(train_rows)} < steps*global_batch_size {expected_events}")
    length_audit = {"train": _length_audit(list(by_id.values()), tokenizer, cfg),
                    "dev": _length_audit(dev_rows, tokenizer, cfg),
                    "test": _length_audit(test_rows, tokenizer, cfg)}
    train_ds, dev_ds = ReasoningDataset(train_rows, tokenizer, cfg), ReasoningDataset(dev_rows, tokenizer, cfg)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    train_loader = DataLoader(train_ds, batch_size=cfg.microbatch_size, shuffle=False, drop_last=True,
                              generator=torch.Generator().manual_seed(cfg.seed + 10001),
                              num_workers=cfg.num_workers, collate_fn=functools.partial(_collate, pad_token_id=pad_id))
    dev_loader = DataLoader(dev_ds, batch_size=cfg.microbatch_size, shuffle=False,
                            generator=torch.Generator().manual_seed(cfg.seed + 10002),
                            num_workers=cfg.num_workers, collate_fn=functools.partial(_collate, pad_token_id=pad_id))
    main, aux, partition = _optimizers(model, cfg)
    model.train()
    main_sched, aux_sched = _scheduler(main, cfg.warmup_steps, cfg.schedule_total_steps), _scheduler(aux, cfg.warmup_steps, cfg.schedule_total_steps)
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank] if device.type == "cuda" else None)
    if cfg.use_bf16:
        if cfg.bf16_shadow_report is None or not cfg.bf16_shadow_report.is_file():
            raise ValueError("--use-bf16 requires a verified --bf16-shadow-report JSON")
        shadow = json.loads(cfg.bf16_shadow_report.read_text(encoding="utf-8"))
        shadow_ok = (isinstance(shadow, Mapping) and
                     (shadow.get("status") in ("pass", "ok") or
                      shadow.get("bf16_shadow_pass") is True or shadow.get("pass") is True))
        if not shadow_ok:
            raise ValueError("bf16 shadow report is not a passing verification")
    recipe = {
        "optimizer": cfg.optimizer, "source": cfg.source, "scope": cfg.scope,
        "main_lr": cfg.main_lr, "aux_lr": cfg.aux_lr, "weight_decay": cfg.weight_decay,
        "adam_betas": [0.9, 0.95], "adam_eps": 1e-8,
        "muon_beta": 0.95, "muon_nesterov": True, "muon_ns_steps": 5,
        "global_batch_size": cfg.global_batch_size, "microbatch_size": cfg.microbatch_size,
        "warmup_steps": cfg.warmup_steps, "steps": cfg.steps,
        "schedule_total_steps": cfg.schedule_total_steps, "decay": "cosine_to_0.1_peak",
        "gradient_clip": cfg.gradient_clip, "max_context": cfg.max_context,
        "max_prompt_tokens": cfg.max_prompt_tokens, "max_target_tokens": cfg.max_target_tokens,
        "seed": cfg.seed, "precision": "bf16_autocast" if cfg.use_bf16 else "fp32",
        "bf16_shadow_report": str(cfg.bf16_shadow_report.resolve()) if cfg.bf16_shadow_report else None,
        "generation_max_new_tokens": cfg.generation_max_new_tokens,
        "device": cfg.device, "num_workers": cfg.num_workers, "generate_final": cfg.generate_final,
        "checkpoint": str(cfg.checkpoint.resolve()), "distribution": cfg.distribution,
        "source_manifest_sha256": canonical_sha256(source_manifest),
        "trainer_protocol": "RR-surface-v5-SCALE", "matmul_precision": cfg.matmul_precision,
        "attn_implementation": attn_implementation, "weight_steps": list(cfg.weight_steps),
        "muon_components": cfg.muon_components, "adamw_hidden_lr": cfg.adamw_hidden_lr,
        "spectral_power": cfg.spectral_power, "spectral_anneal_steps": cfg.spectral_anneal_steps,
        "switch_step": cfg.switch_step, "switch_adamw_lr": cfg.switch_adamw_lr,
        "save_steps": list(cfg.save_steps),
        "tf32": tf32, "code_manifest_sha256": _file_sha256(Path(__file__).parent / "TRAINER_CODE_SHA256.json"),
        "expected_source_registration_sha256": _file_sha256(cfg.expected_source_manifest),
    }
    if dataset_contract is not None:
        recipe["dataset_contract"] = dataset_contract
    data_hash = canonical_sha256({
        "train_unique_content_sha256": _sequence_content_sha256(source_train_rows),
        "schedule_content_sha256": _sequence_content_sha256(events),
        "dev_content_sha256": _sequence_content_sha256(dev_rows),
        "test_content_sha256": _sequence_content_sha256(test_rows),
        "train_event_count": len(train_rows), "schedule_event_count": len(events),
    })
    recipe_hash = canonical_sha256({**recipe, "data_hash": data_hash})
    start_step, cursor = 0, 0
    if cfg.resume:
        start_step, cursor = _restore_checkpoint(cfg.resume, model=model.module if distributed else model,
                                                 main=main, aux=aux, main_sched=main_sched, aux_sched=aux_sched,
                                                 expected_recipe=recipe, expected_recipe_hash=recipe_hash,
                                                 expected_data_hash=data_hash, expected_source_manifest=source_manifest,
                                                 global_batch_size=cfg.global_batch_size,
                                                 max_cursor=len(train_rows))
    ledger = EventLedger(cfg.out_dir / "actual_consumption.jsonl", events, resume_cursor=cursor)
    cfg._active_ledger = ledger
    if cfg.resume and getattr(model, "_restored_surface_consumption", None) != ledger.receipt():
        raise ValueError("Restored checkpoint ledger differs from actual recorded consumption")
    wb = _wandb_init(cfg, recipe_hash, recipe, source_manifest, data_hash) if rank == 0 else None
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_reports: list[dict[str, Any]] = []
    weight_reports: list[dict[str, Any]] = []
    if cfg.resume and (cfg.out_dir / "run_manifest.json").is_file():
        checkpoint_reports.extend(json.loads((cfg.out_dir / "run_manifest.json").read_text()).get("checkpoint_reports", []))
    if rank == 0:
        (cfg.out_dir / "recipe.json").write_text(json.dumps({**recipe, "recipe_hash": recipe_hash,
                                                               "data_hash": data_hash,
                                                               "source_manifest": source_manifest,
                                                               "length_audit": length_audit}, indent=2), encoding="utf-8")
        if 0 in cfg.save_steps and not cfg.resume:
            checkpoint_reports.append(_save_checkpoint(
                cfg.out_dir / "checkpoint-0000.pt", model=model.module if distributed else model,
                main=main, aux=aux, main_sched=main_sched, aux_sched=aux_sched, step=0,
                data_cursor=0, cfg=cfg, partition=partition, recipe=recipe,
                recipe_hash=recipe_hash, data_hash=data_hash, source_manifest=source_manifest))
    iterator = iter(train_loader)
    # A checkpoint cursor is measured in global examples.  The schedule is a
    # deterministic stream, so skipping it restores exact exposure order.
    local_skip = cursor // (cfg.microbatch_size * max(1, world))
    for _ in range(local_skip):
        try:
            next(iterator)
        except StopIteration:
            raise RuntimeError("checkpoint cursor exceeds the available training schedule")
    accum_steps = cfg.global_batch_size // (cfg.microbatch_size * world)
    metrics: list[dict[str, Any]] = []
    metrics_path = cfg.out_dir / "metrics.jsonl"
    metrics_stream = None
    if rank == 0:
        if cfg.resume and (cfg.out_dir / "metrics.json").is_file():
            try:
                previous = json.loads((cfg.out_dir / "metrics.json").read_text(encoding="utf-8"))
                if isinstance(previous, list):
                    metrics.extend(previous)
            except (OSError, ValueError):
                pass
        metrics_stream = metrics_path.open("a" if cfg.resume else "w", encoding="utf-8")
        if not cfg.resume:
            raw_model = model.module if distributed else model
            initial = {"step": 0, "train_loss": None, "dev_loss": evaluate(
                raw_model, dev_loader, device, use_bf16=cfg.use_bf16)["loss"],
                "grad_norm": None, "target_tokens": 0, "lr": main_sched.get_last_lr()[0],
                "time": time.time()}
            metrics.append(initial)
            metrics_stream.write(json.dumps(initial, sort_keys=True) + "\n")
            metrics_stream.flush()
            if wb is not None:
                wb.log(initial, step=0)
    for step in range(start_step + 1, cfg.steps + 1):
        main.zero_grad(set_to_none=True); aux.zero_grad(set_to_none=True)
        loss_value = 0.0
        target_tokens = 0
        for _ in range(accum_steps):
            try:
                batch = next(iterator)
            except StopIteration:
                raise RuntimeError("training schedule exhausted before the requested optimizer step")
            inputs = {k: v.to(device) for k, v in batch.items() if k != "meta"}
            with _autocast(device, cfg.use_bf16):
                output = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False)
                loss = causal_target_loss(output.logits, inputs["labels"])
            (loss / accum_steps).backward()
            ledger.consume(batch["meta"], step)
            loss_value += float(loss.detach().item()) / accum_steps
            target_tokens += int(inputs["labels"].ne(-100).sum().item())
        target_tokens *= world
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip).item())
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"non-finite gradient norm at step {step}")
        main.step(); aux.step(); main_sched.step(); aux_sched.step()
        ledger.commit(step)
        metric = {"step": step, "train_loss": loss_value, "grad_norm": grad_norm,
                  "clip_applied": bool(grad_norm > cfg.gradient_clip), "target_tokens": target_tokens,
                  "lr": main_sched.get_last_lr()[0], "time": time.time(),
                  "actual_events": ledger.cursor, "actual_supervised_tokens": ledger.tokens}
        if step in cfg.weight_steps and rank == 0:
            raw_model = model.module if distributed else model
            metric["dev_loss"] = evaluate(raw_model, dev_loader, device, use_bf16=cfg.use_bf16)["loss"]
            weight_reports.append(_save_weights(
                cfg.out_dir / f"weights-{step:04d}.pt", model=raw_model, step=step,
                data_cursor=step * cfg.global_batch_size, cfg=cfg, recipe_hash=recipe_hash,
                data_hash=data_hash, source_manifest=source_manifest))
            (cfg.out_dir / "weights_index.json").write_text(json.dumps(weight_reports, indent=2), encoding="utf-8")
        if step in cfg.save_steps or step == cfg.steps:
            raw_model = model.module if distributed else model
            if rank == 0:
                if "dev_loss" not in metric:
                    metric["dev_loss"] = evaluate(raw_model, dev_loader, device, use_bf16=cfg.use_bf16)["loss"]
                checkpoint_reports.append(_save_checkpoint(
                    cfg.out_dir / f"checkpoint-{step:04d}.pt", model=raw_model, main=main, aux=aux,
                    main_sched=main_sched, aux_sched=aux_sched, step=step,
                    data_cursor=step * cfg.global_batch_size, cfg=cfg, partition=partition,
                    recipe=recipe, recipe_hash=recipe_hash, data_hash=data_hash,
                    source_manifest=source_manifest))
                if step == cfg.steps and cfg.generate_final and cfg.steps == cfg.schedule_total_steps:
                    _write_predictions(cfg.out_dir / "fit_predictions.jsonl",
                                       generate_predictions(raw_model, _fit_probe_rows(source_train_rows),
                                                            tokenizer, device, cfg, step=step,
                                                            data_hash=data_hash, recipe_hash=recipe_hash))
                    _write_predictions(cfg.out_dir / "dev_predictions.jsonl",
                                       generate_predictions(raw_model, dev_rows, tokenizer, device, cfg, step=step,
                                                            data_hash=data_hash, recipe_hash=recipe_hash))
                    _write_predictions(cfg.out_dir / "predictions.jsonl",
                                       generate_predictions(raw_model, test_rows, tokenizer, device, cfg, step=step,
                                                            data_hash=data_hash, recipe_hash=recipe_hash))
        metrics.append(metric)
        if metrics_stream is not None:
            metrics_stream.write(json.dumps(metric, sort_keys=True) + "\n")
            metrics_stream.flush()
        if wb is not None:
            wb.log(metric, step=step)
        if rank == 0:
            print(json.dumps(metric, sort_keys=True), flush=True)
    if metrics_stream is not None:
        metrics_stream.close()
    if rank == 0:
        (cfg.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        if (start_step >= cfg.steps and cfg.generate_final and
                cfg.steps == cfg.schedule_total_steps and
                not (cfg.out_dir / "predictions.jsonl").exists()):
            raw_model = model.module if distributed else model
            _write_predictions(cfg.out_dir / "fit_predictions.jsonl",
                               generate_predictions(raw_model, _fit_probe_rows(source_train_rows), tokenizer,
                                                    device, cfg, step=cfg.steps,
                                                    data_hash=data_hash, recipe_hash=recipe_hash))
            _write_predictions(cfg.out_dir / "dev_predictions.jsonl",
                               generate_predictions(raw_model, dev_rows, tokenizer, device, cfg, step=cfg.steps,
                                                    data_hash=data_hash, recipe_hash=recipe_hash))
            _write_predictions(cfg.out_dir / "predictions.jsonl",
                               generate_predictions(raw_model, test_rows, tokenizer, device, cfg, step=cfg.steps,
                                                    data_hash=data_hash, recipe_hash=recipe_hash))
    # Preserve a separately named best checkpoint for later diagnostics.  The
    # training loop evaluates dev loss only at configured checkpoint steps, so
    # this is explicitly the best *evaluated checkpoint*, not an unobserved
    # per-step optimum.  A hard link avoids duplicating a multi-gigabyte file.
    best_checkpoint = None
    if rank == 0:
        evaluated = [m for m in metrics
                     if isinstance(m, Mapping) and "dev_loss" in m
                     and m.get("dev_loss") is not None
                     and math.isfinite(float(m["dev_loss"]))]
        if evaluated:
            best_metric = min(evaluated, key=lambda m: (float(m["dev_loss"]), int(m["step"])))
            best_step = int(best_metric["step"])
            source_path = cfg.out_dir / f"checkpoint-{best_step:04d}.pt"
            best_path = cfg.out_dir / "checkpoint-best.pt"
            if source_path.is_file():
                if best_path.exists():
                    best_path.unlink()
                try:
                    os.link(source_path, best_path)
                except OSError:
                    # Some filesystems do not permit hard links; retain the
                    # same semantics with a byte-for-byte fallback copy.
                    import shutil
                    shutil.copyfile(source_path, best_path)
                source_report = next((r for r in checkpoint_reports
                                      if int(r.get("step", -1)) == best_step), None)
                best_checkpoint = {
                    "path": str(best_path),
                    "source_path": str(source_path),
                    "step": best_step,
                    "dev_loss": float(best_metric["dev_loss"]),
                    "sha256": source_report.get("sha256") if source_report else _file_sha256(source_path),
                    "selection": "minimum_dev_loss_among_evaluated_checkpoint_steps",
                }
    actual_receipt = ledger.receipt()
    if actual_receipt["consumed_events"] != cfg.steps * cfg.global_batch_size or actual_receipt["committed_events"] != actual_receipt["consumed_events"]:
        raise ValueError("Actual consumption does not match completed update budget")
    (cfg.out_dir / "ACTUAL_CONSUMPTION.json").write_text(json.dumps(actual_receipt, indent=2), encoding="utf-8")
    final_path = cfg.out_dir / "checkpoint-final.pt"
    if final_path.exists():
        final_path.unlink()
    try:
        os.link(cfg.out_dir / f"checkpoint-{cfg.steps:04d}.pt", final_path)
    except OSError:
        import shutil
        shutil.copyfile(cfg.out_dir / f"checkpoint-{cfg.steps:04d}.pt", final_path)
    result = {"status": "pass", "recipe_hash": recipe_hash, "data_hash": data_hash,
              "actual_consumption": actual_receipt, "final_checkpoint": str(final_path),
              "source_manifest": source_manifest, "steps": cfg.steps,
              "checkpoint": str(cfg.out_dir / f"checkpoint-{cfg.steps:04d}.pt"),
              "predictions": str(cfg.out_dir / "predictions.jsonl"),
              "fit_predictions": str(cfg.out_dir / "fit_predictions.jsonl"),
              "dev_predictions": str(cfg.out_dir / "dev_predictions.jsonl"), "metrics": metrics,
              "partition": partition, "length_audit": length_audit,
              "best_checkpoint": best_checkpoint,
              "checkpoint_reports": checkpoint_reports, "world_size": world}
    if rank == 0:
        # ``train_rows`` is the planned schedule, while only the prefix up to
        # the requested optimizer step was consumed.  Persist both so a short
        # calibration run cannot be mistaken for a full 61,440-exposure run.
        observed_count = min(len(train_rows), cfg.steps * cfg.global_batch_size)
        observed_rows = train_rows[:observed_count]
        family_exposure = dict(collections.Counter(str(row.get("family_id")) for row in observed_rows))
        question_exposure = dict(collections.Counter(str(row.get("id")) for row in observed_rows))
        (cfg.out_dir / "run_manifest.json").write_text(json.dumps({
            "status": "pass", "scope": cfg.scope, "source": cfg.source, "optimizer": cfg.optimizer,
            "distribution": cfg.distribution, "data_hash": data_hash,
            "recipe_hash": recipe_hash, "source_manifest": source_manifest,
            "steps": cfg.steps, "global_batch_size": cfg.global_batch_size,
            "microbatch_size": cfg.microbatch_size, "accumulation_steps": accum_steps,
            "train_events": observed_count, "planned_schedule_events": len(train_rows),
            "schedule_events": len(events), "dev_examples": len(dev_rows),
            "test_examples": len(test_rows), "partition": partition,
            "family_exposure": family_exposure,
            "question_exposure": question_exposure,
            "length_audit": length_audit,
            "actual_consumption": actual_receipt,
            "dataset_contract": dataset_contract,
            "final_checkpoint": str(final_path),
            "checkpoint_reports": checkpoint_reports,
            "weight_reports": weight_reports,
            "best_checkpoint": best_checkpoint,
            "checkpoints": [str(cfg.out_dir / f"checkpoint-{s:04d}.pt")
                             for s in sorted(set(cfg.save_steps) | {cfg.steps}) if s <= cfg.steps]
                         + ([str(cfg.out_dir / "checkpoint-best.pt")] if best_checkpoint else []),
            "prediction_files": {
                "fit": str(cfg.out_dir / "fit_predictions.jsonl"),
                "dev": str(cfg.out_dir / "dev_predictions.jsonl"),
                "test": str(cfg.out_dir / "predictions.jsonl"),
            },
        }, indent=2), encoding="utf-8")
    if wb is not None:
        import wandb
        artifact = wandb.Artifact(f"rr-fantastic-{recipe_hash[:12]}", type="run-manifest")
        for filename in ("recipe.json", "run_manifest.json", "metrics.json", "metrics.jsonl", "ACTUAL_CONSUMPTION.json"):
            artifact_path = cfg.out_dir / filename
            if artifact_path.is_file():
                artifact.add_file(str(artifact_path), name=filename)
        wb.log_artifact(artifact)
        wb.finish()
    ledger.close()
    if distributed:
        torch.distributed.barrier()
    return result


def _parse_args(argv: Sequence[str] | None = None) -> TrainConfig:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True); p.add_argument("--train", type=Path, required=True)
    p.add_argument("--dev", type=Path, required=True); p.add_argument("--test", type=Path)
    p.add_argument("--schedule", type=Path); p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--distribution", choices=("balanced", "longtail"), default="balanced")
    p.add_argument("--optimizer", choices=("adamw", "muon", "spectral", "switch"), default="adamw")
    p.add_argument("--source", default="unknown")
    p.add_argument("--global-batch-size", type=int, default=64); p.add_argument("--microbatch-size", type=int, default=1)
    p.add_argument("--steps", type=int, default=960); p.add_argument("--warmup-steps", type=int, default=48)
    p.add_argument("--schedule-total-steps", type=int, default=960)
    p.add_argument("--main-lr", type=float, default=3e-5); p.add_argument("--aux-lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.0); p.add_argument("--max-context", type=int, default=2048)
    p.add_argument("--max-prompt-tokens", type=int, default=1024); p.add_argument("--max-target-tokens", type=int, default=768)
    p.add_argument("--seed", type=int, default=9201); p.add_argument("--device", default="auto")
    p.add_argument("--use-bf16", action="store_true"); p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--generation-max-new-tokens", type=int, default=768); p.add_argument("--resume", type=Path)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--scope", choices=("development", "smoke"), default="development")
    p.add_argument("--surface-manifest", type=Path, required=True)
    p.add_argument("--expected-source-manifest", type=Path, required=True)
    p.add_argument("--gradient-clip", type=float, default=1.0)
    p.add_argument("--bf16-shadow-report", type=Path)
    p.add_argument("--matmul-precision", choices=("fp32", "tf32"), default="fp32")
    p.add_argument("--skip-generation", action="store_false", dest="generate_final")
    steps_list = lambda text: tuple(int(x) for x in text.split(",") if x.strip())
    p.add_argument("--save-steps", type=steps_list, default=CHECKPOINT_STEPS)
    p.add_argument("--weight-steps", type=steps_list, default=())
    p.add_argument("--muon-components", choices=("all", *MUON_COMPONENT_SUFFIXES), default="all")
    p.add_argument("--adamw-hidden-lr", type=float, default=0.0)
    p.add_argument("--spectral-power", type=float, default=0.0)
    p.add_argument("--spectral-anneal-steps", type=int, default=0)
    p.add_argument("--switch-step", type=int, default=0)
    p.add_argument("--switch-adamw-lr", type=float, default=0.0)
    p.set_defaults(generate_final=False)
    a = p.parse_args(argv)
    return TrainConfig(**vars(a))


def main(argv: Sequence[str] | None = None) -> int:
    cfg = _parse_args(argv)
    result = train(cfg)
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps({k: result[k] for k in ("status", "recipe_hash", "checkpoint", "predictions")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
