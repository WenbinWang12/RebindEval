"""GPU runner for the paired within-family intervention. See MIXED.md."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from . import mixed_data, order, probes
from ..role_followup import sources

HERE = Path(__file__).resolve().parent
GROUP = "300m-adamw"
LR = {"adamw": 1e-4, "muon": 1e-3}
JOBS = {f"{b}-m{m}-{a}": (b, m, a)
        for b in probes.SCHEDULES for m in range(2) for a in LR}
digest = mixed_data.digest


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(obj, sort_keys=True, allow_nan=False) + "\n").encode()
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)
    tmp.replace(path)


def protocol():
    trainer = json.loads((probes.VT / "TRAINER_CODE_SHA256.json").read_bytes())["files"]
    for f, expected in trainer.items():
        if probes.sha(probes.VT / f) != expected:
            raise ValueError(f"Trainer file changed: {f}")
    files = [HERE / f for f in ("mixed.py", "mixed_data.py", "order.py", "probes.py", "infer.py")]
    files += [probes.VT / "vt_task.py", sources.HERE / "sources.py"]
    return dict(base=sources.GROUPS[GROUP], jobs=JOBS, main_lr=LR, aux_lr=3e-5,
                seed=20261022, warmup=48, steps=682, batch=64, microbatch=16,
                clip=1., weight_decay=0., train_matmul="tf32", trainer=trainer,
                code={f.name: probes.sha(f) for f in files})


def prepare(root):
    data = root / "vt"
    if not data.exists():
        subprocess.run([sys.executable, str(probes.VT / "vt_generate.py"), "--out", str(data)], check=True)
    plan = protocol()
    plan["panels"] = {}
    for block in probes.SCHEDULES:
        for mirror in range(2):
            *_, audit = mixed_data.build(data, block, mirror)
            plan["panels"][f"{block}-m{mirror}"] = audit
    dst = root / "mixed" / "plan.json"
    if dst.exists() and digest(json.loads(dst.read_bytes())) != digest(plan):
        raise ValueError("Conflicting mixed plan. Use a different output root.")
    save(dst, plan)
    print("mixed plan", digest(plan), "jobs", list(JOBS), flush=True)


def step_model(model, tr, opts, sched, encoded, ids, pad, device, micro=16):
    """One E4F global batch with per-example target CE and gradient accumulation."""
    import torch
    if not ids or len(ids) % micro:
        raise ValueError("Invalid global batch")
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    total, tokens = 0., 0
    for j in range(0, len(ids), micro):
        batch = tr._collate([encoded[r] for r in ids[j:j + micro]], pad)
        labels = batch["labels"].to(device)
        tokens += int(batch["labels"][:, 1:].ne(-100).sum())
        logits = model(input_ids=batch["input_ids"].to(device),
                       attention_mask=batch["attention_mask"].to(device), use_cache=False).logits
        loss = tr.causal_target_loss(logits, labels) / (len(ids) // micro)
        loss.backward()
        total += loss.detach().item()
        del logits, loss
    if not math.isfinite(total) or any(p.grad is None for p in model.parameters() if p.requires_grad):
        raise ValueError("Invalid loss or missing gradient")
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
    current = [opt.param_groups[0]["lr"] for opt in opts]
    for opt in opts:
        opt.step()
    for s in sched:
        s.step()
    return dict(train_loss=total, target_tokens=tokens, grad_norm=norm, lr=current[0], aux_lr=current[1])


def train(base, tr, rows, ids, arm, jobdir, steps, device, meta):
    """Follow the Table 3 reassignment recipe with a new role map, never register as v1."""
    import torch
    cfg = tr.TrainConfig(base, Path("train.jsonl"), Path("dev_monitor.jsonl"), jobdir,
                         optimizer=arm, main_lr=LR[arm], aux_lr=3e-5, steps=steps,
                         schedule_total_steps=682, microbatch_size=16, seed=20261022, matmul_precision="tf32")
    tr._seed_everything(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    tok = tr._load_tokenizer(base)
    encoded = {}
    for rid in sorted(set(ids[:steps * 64])):
        item = tr.encode_example(rows[rid], tok, max_context=2048, max_prompt_tokens=1024, max_target_tokens=768)
        encoded[rid] = {k: item[k] for k in ("input_ids", "labels")}
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = tr._load_model(base, device, "sdpa").train()
    main, aux, partition = tr._optimizers(model, cfg)
    if partition["hidden_matrix_count"] != 224 or not partition["unique_coverage_pass"]:
        raise ValueError("Wrong parameter partition")
    opts = (main, aux)
    sched = [tr._scheduler(opt, 48, 682) for opt in opts]
    metrics = []
    for i in range(steps):
        m = step_model(model, tr, opts, sched, encoded, ids[i * 64:(i + 1) * 64], pad, device)
        metrics.append(dict(step=i+1, **m))
        if i == 0 or (i + 1) % 25 == 0 or i + 1 == steps:
            print(meta["job"], i + 1, m, flush=True)
            save(jobdir / "metrics.json", metrics)
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite trained weights")
    weights = jobdir / "weights.pt"
    tmp = jobdir / "weights.part"
    torch.save(model.state_dict(), tmp)
    tmp.replace(weights)
    stamp = dict(**meta, weights_sha256=sources.sha(weights),
                 encoding_sha256=digest(encoded), metrics_sha256=digest(metrics),
                 target_tokens=sum(m["target_tokens"] for m in metrics),
                 final_train_loss=metrics[-1]["train_loss"])
    save(jobdir / "trained.json", stamp)
    return stamp


def run_cell(root, plan, job, smoke=False):
    import torch
    import transformers
    from .infer import generate
    from ..role_followup.run import load_model
    sys.path.insert(0, str(probes.VT))
    import train_surface as tr
    if Path(tr.__file__).resolve() != (probes.VT / "train_surface.py").resolve():
        raise RuntimeError("Unexpected E4F module")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one allocated CUDA device per worker")
    block, mirror, arm = JOBS[job]
    rows, ids, test, audit = mixed_data.build(root / "vt", block, mirror)
    if audit != plan["panels"][f"{block}-m{mirror}"]:
        raise ValueError("Training or evaluation input mismatch")
    steps = 1 if smoke else 682
    device = torch.device("cuda:0")
    sub = root / "mixed" / ("smoke" if smoke else "runs") / job
    sub.mkdir(parents=True, exist_ok=True)
    base, receipt = sources.stage(GROUP, "base")
    meta = dict(job=job, steps=steps, plan=digest(plan), audit=digest(audit), base=receipt,
                torch=str(torch.__version__), transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(0))
    stamp_path = sub / "trained.json"
    weights = sub / "weights.pt"
    if stamp_path.exists():
        stamp = json.loads(stamp_path.read_bytes())
        metrics = json.loads((sub / "metrics.json").read_bytes())
        if (any(meta[k] != stamp[k] for k in ("job", "steps", "plan", "audit", "base"))
                or stamp["weights_sha256"] != sources.sha(weights)
                or stamp["metrics_sha256"] != digest(metrics) or len(metrics) != steps):
            raise ValueError("Mismatched training receipt")
    else:
        stamp = train(base, tr, rows, ids, arm, sub, steps, device, meta)
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model, tok = load_model(base, device)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    if smoke:
        test = test[:6] + test[-4:]
    predictions = generate(model, tok, test, batch=16)
    for r, pred in zip(test, predictions, strict=True):
        if (pred["id"] != r["id"] or pred["valid"] != order.valid(r, pred["generated_text"])):
            raise ValueError(f"Scoring mismatch: {r['id']}")
    save(sub / "scored.json.gz", dict(receipt=stamp, predictions=predictions))
    print("finished", job, len(test), flush=True)


def worker(root, plan, only, smoke):
    """One process per allocated device. Other processes take disjoint jobs."""
    import fcntl
    if len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) != 1 or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one allocated GPU")
    jobs = [only] if only else (list(JOBS)[:2] if smoke else list(JOBS))
    for job in jobs:
        sub = root / "mixed" / ("smoke" if smoke else "runs") / job
        sub.mkdir(parents=True, exist_ok=True)
        with (sub / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (sub / "scored.json.gz").exists():
                continue
            run_cell(root, plan, job, smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "worker", "report"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--job", choices=tuple(JOBS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if (args.smoke or args.job) and args.action != "worker":
        parser.error("--job and --smoke apply only to worker")
    if args.action == "prepare":
        return prepare(root)
    plan = json.loads((root / "mixed/plan.json").read_bytes())
    if digest({k: v for k, v in plan.items() if k != "panels"}) != digest(protocol()):
        raise ValueError("Configuration changed after preparation")
    if args.action == "worker":
        return worker(root, plan, args.job, args.smoke)
    from .mixed_report import report
    report(root, plan)


if __name__ == "__main__":
    main()
