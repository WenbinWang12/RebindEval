"""Regenerate the four selected SmolLM3 VarTrace states with the original trainer."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys


TOOLS = Path(__file__).resolve().parents[1]
SRC = TOOLS / "open_adamw_vt"
VT = TOOLS / "e4f_code" / "vartrace"
REPO = "HuggingFaceTB/SmolLM3-3B-Base"
REVISION = "d78a42f79198603e614095753484a04c10c2b940"
RATES = {"adamw": 1e-5, "muon": 3e-4}
# Original selected-run config.json records in OpenModels_VarTrace_12/audit.
# Tuple fields are rotation, order seed, supervised tokens and schedule SHA256.
BLOCKS = {
    "k0": (0, 20261022, 2928432, "c55863573778453d1c0fa69323fb1cbf66442e38672d11255c0cb56704128285"),
    "k2": (2, 20261021, 2847070, "338510ff688f607d86b1f983f3b40ff2ea562d63e8d2c18c8af37d4d8fcacd70"),
}
DATA = {
    "train.jsonl": "62c52831a086666c6bc04c20c60ebacb541c821cff9777aa9aacb00b752fef03",
    "dev_monitor.jsonl": "fb005652b706ab3a45dbec644d7d979954a86c75a9816224057b2fa3dfda2e07",
    "probe_M.jsonl": "e97d157237718c55d4a05cd8e4b8d305a80c8128c76efbd35c0b30133cfd34ff",
    "probe_G1.jsonl": "808f2ed1115d7528f2c3cd0a4c231d4dd21666d75954f48b4729d895ea82bec5",
    "probe_G2.jsonl": "e7913e5564734889ed7a67855e7477eb31583b131e83d7831dafd5290a89b5cf",
    "probe_S.jsonl": "652e0e87db952c5fa63ea5e6a0c6db5d92587c02de87553435c15298570a944b",
    **{f"schedules/schedule_{block}_s{seed}.jsonl": sha
       for block, (_, seed, _, sha) in BLOCKS.items()},
}
# Pin both the LFS objects and Git blobs for offline copies of the base.
BASE = {
    "config.json": "975eb9a0acea3b739ecdbc4a4f615d688b27b407",
    "generation_config.json": "e0b85d8040e51ed5efddf6a2501c3a462b40e6da",
    "model-00001-of-00002.safetensors": "7e270ac568ee1880ddbadad66ccdcd9906d52415e8904e2f300c75250b9c7d49",
    "model-00002-of-00002.safetensors": "c6a6e7690a66dcc386a6a9b456686e7c308d45cba884d116c928dafa7fa987ae",
    "model.safetensors.index.json": "ee6c028c012814d385be51c1d537c345c9fa9457",
    "special_tokens_map.json": "d2a1bbca9df5663dbd63c80560824f8aef02cf9e",
    "tokenizer.json": "ab4da6b2aa68247e9c0fa9b97fc7fcc796505038d01f7e144522a65ce0dbd2e5",
    "tokenizer_config.json": "c57d419f2a96470776f99fa37a9143363d3ae047",
}


def _read(path):
    return json.loads(path.read_bytes())


def _digest(path, *, git_blob=False):
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode()) if git_blob else hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify(base, data):
    if ((base / "REVISION").read_text().strip() != REVISION
            or (base / "model.safetensors").exists() or (base / "adapter_config.json").exists()):
        raise ValueError("Expected the original sharded SmolLM3-3B-Base release")
    for folder, files in ((base, BASE), (data, DATA)):
        for name, expected in files.items():
            if _digest(folder / name, git_blob=len(expected) == 40) != expected:
                raise ValueError(f"Unexpected file contents in {folder / name}")
    audit = _read(data / "DATA_AUDIT.json")
    if (audit["status"] != "pass" or audit["manifest_sha256"] != _digest(data / "manifest.json")
            or audit["checks"]["schedules_pass_contract"] != 12):
        raise ValueError("Incomplete VarTrace audit")


def verify_inputs(root: Path):
    source = Path(root).resolve() / "sources" / "smol3b"
    _verify(source / "base", source / "vartrace")


def prepare(root: Path) -> Path:
    """Run once on CPU before starting workers. Existing verified files work offline."""
    source = Path(root).resolve() / "sources" / "smol3b"
    base, data = source / "base", source / "vartrace"
    source.mkdir(parents=True, exist_ok=True)
    if not base.exists():
        command = [sys.executable, str(SRC / "prepare.py"), str(source), "smol3b"]
        if shutil.which("curl"):
            command.append("--curl")
        subprocess.run(command, check=True)
        (source / REPO.split("/")[-1]).rename(base)
    if not data.exists():
        subprocess.run([sys.executable, str(VT / "vt_generate.py"), "--out", str(data)], check=True)
    if not (data / "DATA_AUDIT.json").exists():
        subprocess.run([sys.executable, str(VT / "vt_audit.py"), "--data", str(data)], check=True)
    _verify(base, data)
    return base


def _command(base, data, out, block, arm):
    rotation, seed, _, _ = BLOCKS[block]
    command = [sys.executable, "-u", str(SRC / "train.py"), "--model", str(base),
               "--data-dir", str(data), "--out-dir", str(out), "--optimizer", arm,
               "--lr", str(RATES[arm]), "--aux-lr", "3e-5", "--steps", "682",
               "--microbatch", "16", "--rotation", str(rotation), "--seed", str(seed),
               "--quick-step", "0"]
    if block == "k0":
        command.append("--with-val")
    return command


def _check_run(out, block, arm):
    cfg, done = _read(out / "config.json"), _read(out / "COMPLETE.json")
    rotation, seed, tokens, digest = BLOCKS[block]
    expected = dict(repo=REPO, REVISION=REVISION, optimizer=arm, lr=RATES[arm], aux_lr=3e-5,
                    steps=682, global_batch=64, microbatch=16, schedule_steps=682, warmup=48,
                    rotation=rotation, seed=seed, quick_step=0, with_val=block == "k0",
                    no_save_weights=False, offload=False, weight_decay=0., clip=1., autocast="bf16")
    schedule = dict(protocol="RR-vartrace-v1-E1", train_sha256=DATA["train.jsonl"],
                    schedule=f"schedule_{block}_s{seed}", schedule_sha256=digest,
                    events=43648, supervised_tokens=tokens)
    if (any(cfg.get(k) != v for k, v in expected.items())
            or any(cfg["data"].get(k) != v for k, v in schedule.items())
            or cfg["code_sha256"]["train.py"] != _digest(SRC / "train.py")
            or cfg["code_sha256"]["optim.py"] != _digest(VT / "reuse" / "optim.py")
            or done["step"] != 682 or done["consumed"] != 43648):
        raise ValueError(f"Incorrect VarTrace run in {out}")
    metrics = [json.loads(line) for line in (out / "metrics.jsonl").read_bytes().splitlines()]
    if (len(metrics) != 682 or sum(row["target_tokens"] for row in metrics) != tokens
            or any(row["step"] != i or not 0 <= row["train_loss"] < math.inf
                   or not 0 <= row["grad_norm"] < math.inf or row["target_tokens"] <= 0
                   for i, row in enumerate(metrics, 1))):
        raise ValueError(f"Invalid VarTrace training trace in {out}")
    panels = {"M": 256, "G1": 256, "G2": 768}
    if block == "k0":
        panels["S"] = 512
    if done["results"] != _read(out / "step0682.json") or done["results"].keys() != panels.keys():
        raise ValueError(f"Inconsistent VarTrace evaluation in {out}")
    for panel, n in panels.items():
        rows = [json.loads(line) for line in (out / f"step0682_{panel}.jsonl").read_bytes().splitlines()]
        result = done["results"][panel]
        if len(rows) != n or len({r["id"] for r in rows}) != n or result["n"] != n:
            raise ValueError(f"Incomplete {panel} in {out}")
        for key in ("valid", "answer", "exact"):
            if (any(type(r[key]) is not bool for r in rows)
                    or result[key] != 100.0 * sum(r[key] for r in rows) / n):
                raise ValueError(f"Inconsistent {panel} {key} in {out}")


def _check_weights(base, weights):
    import torch

    # Inspect the checkpoint without allocating a second model on the GPU.
    state = torch.load(weights, map_location="meta", weights_only=True, mmap=True)
    names = set(_read(base / "model.safetensors.index.json")["weight_map"])
    names.update(("model.embed_tokens.weight", "lm_head.weight"))
    if (set(state) != names or any(x.dtype != torch.float32 for x in state.values())
            or sum(x.numel() for k, x in state.items() if k != "lm_head.weight") != 3075098624
            or state["lm_head.weight"].shape != (128256, 2048)):
        raise ValueError(f"Invalid SmolLM3 state dict in {weights}")


def replay(root: Path, block: str, arm: str) -> Path:
    """Train one selected block and optimizer, returning the audited FP32 state dict path."""
    if block not in BLOCKS or arm not in RATES:
        raise ValueError("Expected k0 or k2 and adamw or muon")
    root = Path(root).resolve()
    source, out = root / "sources" / "smol3b", root / "replay" / f"{block}_{arm}"
    base, data = source / "base", source / "vartrace"
    weights, verified = out / "weights0682.pt", out / "VERIFIED.json"
    if not (out / "COMPLETE.json").exists():
        if out.exists():
            raise FileExistsError(f"Check the incomplete run before retrying {out}")
        # A fresh interpreter checks the inherited scheduler mask without holding GPU memory.
        subprocess.run([sys.executable, "-c",
                        "import torch\nif torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():"
                        "\n    raise SystemExit('Allocate one visible BF16-capable GPU')"], check=True)
        _verify(base, data)
        out.mkdir(parents=True)
        with (out / "run.log").open("x") as log:
            subprocess.run(_command(base, data, out, block, arm), check=True,
                           env=dict(os.environ, HF_HUB_OFFLINE="1"), stdout=log, stderr=subprocess.STDOUT)
    _check_run(out, block, arm)
    _check_weights(base, weights)
    record = dict(step=682, block=block, optimizer=arm, weights_sha256=_digest(weights))
    if verified.exists():
        if _read(verified) != record:
            raise ValueError(f"Replay weights changed in {out}")
    else:
        tmp = out / "VERIFIED.partial"
        tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        tmp.replace(verified)
    return weights
