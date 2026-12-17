"""Greedy VarTrace evaluation without any parameter update or demonstrations."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from sources import identify, pretraining
from train import evaluate, save


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    start = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(20261022)
    torch.set_float32_matmul_precision("high")
    kind = json.loads((args.model / "config.json").read_text())["model_type"]
    repo, rev = identify(args.model, kind)
    out = args.out_dir
    out.mkdir(exist_ok=False, parents=True)
    print("Loading base", repo, flush=True)
    if kind == "qwen":
        from qwen7 import load_model
        from qwen_tokenizer import build_tokenizer
        tok = build_tokenizer(args.model)
        model = load_model(args.model)
    else:
        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, use_safetensors=True,
                                                   dtype=torch.float32, attn_implementation="sdpa")
    model.cuda().eval()
    code = [Path(sys.modules[m].__file__) for m in
            ("__main__", "sources", "train", "probes", "vt_task", "vt_generate", "vt_rescore", "qwen7", "qwen_tokenizer")
            if m in sys.modules]
    config = dict(repo=repo, REVISION=rev, pretrain_optimizer=pretraining(repo), step=0, consumed=0,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  transformers=transformers.__version__, autocast="bf16", eos_token_id=tok.eos_token_id,
                  code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in code})
    save(out / "config.json", config)
    print("Greedy evaluation", flush=True)
    result = evaluate(model, tok, args.data_dir, out, step=0, quick=False)
    print("Evaluation", 0, result, flush=True)
    save(out / "step0000.json", result)
    save(out / "COMPLETE.json", dict(step=0, consumed=0, results=result,
                                     peak_gib=torch.cuda.max_memory_allocated()/2**30,
                                     seconds=time.monotonic()-start))


if __name__ == "__main__":
    main()
