"""Fixed-recipe width replication of the registered 300M optimizer crossover."""
import argparse
import os
from pathlib import Path

from . import ch_symmetric as sym

ch, D = sym.ch, sym.D
ANCHOR = "3e9c05c5c8049b771c4cdfda590a9cb8be848ca347c7836d1f9a000d3f210de0"
MICRO = {"130m": 16, "520m": 8, "1.2b": 4}


def plan_for(c, t, size):
    anchor = ch.run.load(c / "anchor_300m.json")
    template = sym.build_plan(c, t)
    if D(anchor) != ANCHOR or D({**template, "code": anchor["code"]}) != ANCHOR:
        raise ValueError("Changed data, schedules, or endpoints relative to 300M")
    group = size + "-adamw"
    b = ch.sources.GROUPS[group]
    base = dict(repo=b["repo"], revision=b["revision"], subfolder="", sha256=b["sha256"])
    if (b["size"] != size or b["pretrain"] != "adamw" or
            base["sha256"]["tokenizer.json"] != ch.run.TOKENIZER or 64 % MICRO[size]):
        raise ValueError("Incompatible base, tokenizer or batch")
    scale = dict(group=group, base=base, microbatch=MICRO[size], global_batch=64,
                 eval_batch=ch.BATCH, monitor_batch=8, hidden_matrices=224,
                 anchor_300m=ANCHOR, launcher=ch.probes.sha(Path(__file__)),
                 lr_policy="carry the fixed 300M peak rates to every scale, no tuning")
    return dict(template, schema=2, scale=scale)


def prepare(c, t):
    from transformers import AutoTokenizer
    from safetensors import safe_open
    # sym.prepare also checks the actual PyTorch learning rates at every step.
    sym.prepare(c, t)
    for size in MICRO:
        plan = plan_for(c, t, size)
        scale = plan["scale"]
        base, receipt = ch.sources.stage(scale["group"], "base")
        cfg = ch.run.load(base/"config.json")
        tok = AutoTokenizer.from_pretrained(base, local_files_only=True, use_fast=True)
        with safe_open(base/"model.safetensors", framework="pt", device="cpu") as f:
            count = sum(k.startswith("model.layers.") and len(f.get_slice(k).get_shape()) == 2
                        for k in f.keys())
        if (receipt != scale["base"] or cfg["model_type"] != "llama" or
                count != 7*cfg["num_hidden_layers"] or count != scale["hidden_matrices"] or
                not tok.is_fast or tok.eos_token_id != 128001):
            raise ValueError("Incompatible weights or model configuration " + size)
        path = c/size/"plan.json"
        if path.exists() and D(ch.run.load(path)) != D(plan):
            raise ValueError("Existing output has a different plan " + size)
        ch.run.save(path, plan)
        print("REGISTERED", size, D(plan), "microbatch", scale["microbatch"], flush=True)


def checked(c,t):
    plans = {}
    for size in MICRO:
        plan = ch.run.load(c/size/"plan.json")
        if D(plan) != D(plan_for(c, t, size)):
            raise ValueError("Scale-specific plan mismatch " + size)
        plans[size] = plan
    return plans


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("action", choices=("prepare", "check", "worker", "status"))
    action = arg.parse_args().action
    q,t,c = (Path(os.environ[k]).resolve() for k in ("Q","T","X"))
    if action == "prepare":
        prepare(c, t)
        return
    plans = checked(c, t)
    if action == "worker":
        import torch
        ch.run.setup()
        # Minimize cross-device variation within one comparison. Either host
        # can finish every scale if the other one stays occupied.
        order = list(MICRO)
        if "H200" in torch.cuda.get_device_name(0):
            order.reverse()
        for size in order:
            print("SCALE", size, D(plans[size]), flush=True)
            sym.worker(q, t, c, plans[size], output=c/size)
        return
    for size, plan in plans.items():
        paths = [c/size/"runs"/key for key in plan["jobs"]]
        complete = 0
        for p in paths:
            if (p/"done.json").exists():
                item = ch.run.load(p/"done.json")
                if item["meta"]["plan"] != D(plan) or set(item["result"]) != set(sym.LABELS):
                    raise ValueError("Inconsistent receipt " + str(p))
                complete += 1
        counts = {n:sum((p/(n+".json.gz")).exists() for p in paths) for n in sym.LABELS}
        print(size,D(plan),"done",complete,"/16","readouts",sum(counts.values()),"/80",counts)


if __name__ == "__main__":
    main()
