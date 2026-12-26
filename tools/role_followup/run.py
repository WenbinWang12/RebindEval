"""One frozen VarTrace source setting per worker, with atomic per-arm resume."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import os
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import delta, panel, report, score, sources
else:
    import delta, panel, report, score, sources

HERE = sources.HERE
PANEL_SHA = "1673305e3228f891182bed013d9813b343c568742cbb4bf7b6fd6cd0dc17e169"


def protocol():
    files = [HERE / (name + ".py") for name in ("run", "score", "report", "sources", "panel", "delta")]
    files += [panel.VT / "vt_generate.py", panel.VT / "vt_task.py", sources.BASES,
              HERE.parent / "analysis/vt_rescore.py", HERE.parent / "open_adamw_vt/probes.py",
              HERE.parent / "role_gradient_decomp_20261225.py"]
    return dict(code={p.relative_to(HERE.parent).as_posix(): sources.sha(p) for p in files},
                panel=PANEL_SHA, files=panel.FILES, revisions=sources.REVISIONS,
                groups={g: sources.arms(g) for g in sources.GROUPS})


def prepare(root):
    from tokenizers import Tokenizer
    packet = root / "packet"
    packet.mkdir(parents=True, exist_ok=True)
    plan = protocol()
    if (packet / "protocol.json").exists() and report.load(packet / "protocol.json") != plan:
        raise ValueError("Different code or settings. Use a new run directory")
    data = root / "vt"
    if not data.exists():
        subprocess.run([sys.executable, str(panel.VT / "vt_generate.py"), "--out", str(data)], check=True)
    tok = sources.download("130m-adamw", "none", "tokenizer.json")
    if sources.sha(tok) != panel.TOKENIZER:
        raise ValueError("Unexpected tokenizer")
    tokenizer = Tokenizer.from_file(str(tok))
    sample = panel.build(data, lambda text: tokenizer.encode(text, add_special_tokens=False).ids)
    if sample["sha256"] != PANEL_SHA:
        raise ValueError("The generated panel differs from the frozen panel")
    report.save(root / "panel.json.gz", sample)
    report.save(packet / "protocol.json", plan)
    report.save(packet / "coverage.json", sample["flow"])
    print(sample["flow"], flush=True)


def frozen(root):
    panel.validate(root / "vt")
    plan = report.load(root / "packet/protocol.json")
    sample = report.load(root / "panel.json.gz")
    if (plan != protocol() or sample["sha256"] != PANEL_SHA
            or panel.vt_task.digest(sample["pairs"]) != PANEL_SHA):
        raise ValueError("Inconsistent code, panel or protocol")
    return panel.vt_task.digest(plan), sample


def load_model(folder, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(folder, use_fast=True, local_files_only=True)
    model, info = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, torch_dtype=torch.float32, attn_implementation="eager",
        use_safetensors=True, output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Model failed strict load: {info}")
    if model.config.model_type != "llama" or not tokenizer.is_fast:
        raise ValueError("Expected native Llama and fast tokenizer")
    return model.to(device).eval(), tokenizer


def worker(root, group, batch, only=None):
    import torch
    import transformers
    key, sample = frozen(root)
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("The worker needs an allocated CUDA device")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    common = dict(group=group, protocol=key, gpu=torch.cuda.get_device_name(0),
                  torch=str(torch.__version__), transformers=transformers.__version__, batch=batch)
    data, target = root / "vt", root / "packet" / group
    target.mkdir(parents=True, exist_ok=True)
    dirs = {}
    tasks = [*sources.arms(group), "delta"]
    if only is not None and only not in tasks:
        raise ValueError(only)
    for arm in ([only] if only else tasks):
        path = target / (arm + ".json.gz")
        if path.exists():
            old = report.load(path)
            if (old["protocol"], old["group"], old["arm"]) != (key, group, arm):
                raise ValueError(f"Incompatible result {path}")
            print("Resuming, already complete", group, arm, flush=True)
            continue
        print("Starting", group, arm, flush=True)
        if arm == "delta":
            for side in sources.ARMS:
                if side not in dirs:
                    dirs[side] = sources.stage(group, side)[0]
            folder, asset = sources.stage(group, "base")
            model, tok = load_model(folder, device)
            result = delta.compute(model, tok, panel.rows(data / "probe_M.jsonl"), dirs, device)
            result["base_revision_known"] = sources.GROUPS[group]["size"] != "130m"
        else:
            folder, asset = sources.stage(group, arm)
            dirs[arm] = folder
            model, tok = load_model(folder, device)
            pairs = sample["pairs"]
            result = dict(site_ids=[p["id"] for p in pairs], logps=score.score_sites(model, tok, pairs, batch))
            result["generation"] = score.generation(model, tok, data, batch)
        report.save(path, dict(**common, arm=arm, asset=asset, **result))
        print("Finished", group, arm, flush=True)
        del model, tok, result
        gc.collect()
        torch.cuda.empty_cache()


def launch(root, gpus, batch):
    """Indices refer to the process's existing CUDA visibility list."""
    import torch
    if not gpus or len(set(gpus)) != len(gpus) or not all(0 <= i < torch.cuda.device_count() for i in gpus):
        raise ValueError("Pass distinct allocated, visible GPU indices")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible is not None else [str(i) for i in range(torch.cuda.device_count())]
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    groups = list(sources.GROUPS)

    def lane(i):
        failures = []
        for group in groups[i::len(gpus)]:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[gpus[i]], TOKENIZERS_PARALLELISM="false")
            print(f"GPU {gpus[i]} -> {group}", flush=True)
            with (logs / (group + ".log")).open("a", encoding="utf-8") as log:
                p = subprocess.run([sys.executable, "-u", str(HERE / "run.py"), "worker",
                                    "--root", str(root), "--group", group, "--batch", str(batch)],
                                   env=env, stdout=log, stderr=subprocess.STDOUT)
            if p.returncode:
                failures.append(group)
        return failures

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        failed = [g for lane_errors in pool.map(lane, range(len(gpus))) for g in lane_errors]
    if failed:
        raise RuntimeError(f"Inspect logs for {failed}. No complete summary was written.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "worker", "run", "report"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--gpus", nargs="+", type=int)
    p.add_argument("--group", choices=tuple(sources.GROUPS))
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    root = args.root.resolve()
    if not 1 <= args.batch <= 64:
        p.error("Batch size must be between 1 and 64")
    if args.action == "worker":
        if not args.group:
            p.error("worker requires --group")
        import fcntl
        with (root / (args.group + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            worker(root, args.group, args.batch)
        return
    if args.action == "report":
        report.summarize(root, *frozen(root))
        return
    if args.action == "run" and not args.gpus:
        p.error("run requires --gpus")
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    with (root / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "prepare" or not (root / "packet/protocol.json").exists():
            prepare(root)
        if args.action == "run":
            key, sample = frozen(root)
            launch(root, args.gpus, args.batch)
            report.summarize(root, key, sample)


if __name__ == "__main__":
    main()
