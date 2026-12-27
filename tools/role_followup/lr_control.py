"""Prepare, queue and publish the fixed VarTrace learning-rate control."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import panel, sources

REPO = Path(__file__).resolve().parents[2]
START = "14d0ddb888dff54180470870c01d0b458a0207c4"
BRANCH = "experiment/spectral-lr-control-20261227"
RESULTS = REPO / "results/spectral_lr_control_20261227"
BASE = "300m-adamw"
REVISION = "bbaf9e556f0bada88639104d6bda6aa5583f188f"
ORDER_SEED = 20261023
EVAL_STEPS = (20, 30, 45, 70, 100, 150, 220, 320, 460, 682)
BATCHES = ((0, "3e-4"), (2, "3e-4"), (0, "1e-4"), (0, "1e-3"))
ARMS = {
    f"k{rotation}-o23_lr{lr}_p{power}": {
        "rotation": rotation, "lr": lr, "power": power, "batch": batch,
        "primary": lr == "3e-4",
    }
    for batch, (rotation, lr) in enumerate(BATCHES, 1)
    for power in ("0", "0.5", "1")
}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load(path):
    return json.loads(path.read_bytes())


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def save(path, value):
    atomic(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def git(*args, env=None):
    return subprocess.check_output(["git", *args], cwd=REPO, env=env, text=True)


def prepare(root):
    from . import delta
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "vt" / "manifest.json").exists():
        subprocess.run(
            [sys.executable, str(panel.VT / "vt_generate.py"), "--out", str(root / "vt")],
            check=True,
        )
    data = root / "vt"
    panel.validate(data)
    anchors = list(panel.rows(data / "probe_M.jsonl"))
    delta._validate_anchors(anchors)
    schedule_hashes = {}
    train_ids = {row["id"] for row in panel.rows(data / "train.jsonl")}
    for rotation in (0, 2):
        name = f"schedules/schedule_k{rotation}_s{ORDER_SEED}.jsonl"
        path = data / name
        rows = list(panel.rows(path))
        if len(rows) != 682 * 64 or any(
            event["position"] != index or event["id"] not in train_ids
            for index, event in enumerate(rows)
        ):
            raise ValueError(f"Schedule does not have 682 ordered full batches: {path}")
        schedule_hashes[name] = sources.sha(path)
    _, receipt = sources.stage(BASE, "base")
    if receipt["repo"] != "OptimizerStudy/adamw_300m_4" or receipt["revision"] != REVISION:
        raise ValueError("Incorrect frozen base checkpoint")
    files = (
        "tools/e4f_code/vartrace/train_surface.py",
        "tools/e4f_code/vartrace/reuse/optim_e4c.py",
        "tools/e4f_code/vartrace/vt_generate.py",
        "tools/role_followup/score.py",
        "tools/role_followup/delta.py",
        "tools/role_followup/spectral_delta.py",
    )
    manifest = {
        "start_commit": START,
        "base": receipt,
        "training": {
            "optimizer": "spectral", "spectral_anneal_steps": 0, "steps": 682,
            "schedule_total_steps": 682, "warmup_steps": 48, "global_batch_size": 64,
            "microbatch_size": 8, "training_seed": 20261022, "aux_lr": 3e-5,
            "weight_decay": 0, "gradient_clip": 1.0, "beta": 0.95, "nesterov": True,
            "matmul_precision": "tf32", "order_seed": ORDER_SEED,
        },
        "arms": ARMS,
        "eval_steps": list(EVAL_STEPS),
        "analysis": {
            "equal_fit_gold_m_nll": .01, "bootstrap_draws": 20000, "family_seed": 20261227,
            "preregistration": "tools/role_followup/SPECTRAL_LR_ANALYSIS.md",
        },
        "original_file_sha256": {name: sources.sha(REPO / name) for name in files},
        "fixed_data_sha256": {**panel.FILES, **schedule_hashes},
        "step_counts": {name: 682 for name in schedule_hashes},
    }
    manifest_path = root / "experiment_manifest.json"
    if manifest_path.exists() and load(manifest_path) != manifest:
        raise ValueError("Prepared inputs differ from the existing experiment manifest")
    save(manifest_path, manifest)
    save(RESULTS / manifest_path.name, manifest)
    print(f"Prepared {len(ARMS)} cells and both 682-step schedules", flush=True)


def initial_status():
    return {
        "updated_utc": now(),
        "jobs": {
            arm: dict(phase="pending", stage=None, gpu=None, attempts=[])
            for arm in ARMS
        },
        "baseline": {"phase": "pending", "attempts": []},
        "projection": {"phase": "pending", "attempts": []},
        "published_batches": [],
    }


def publish(root, status, label, push):
    status["updated_utc"] = now()
    save(root / "status.json", status)
    save(RESULTS / "latest_status.json", status)
    lines = [
        "# VarTrace Spectral 固定学习率实验进度", "",
        f"更新时间 {status['updated_utc']} UTC。", "",
        "| 批次 | 训练单元 | 状态 | 阶段 |", "|---|---|---|---|",
    ]
    for arm, setup in ARMS.items():
        job = status["jobs"][arm]
        lines.append(f"| {setup['batch']} | {arm} | {job['phase']} | {job['stage'] or ''} |")
    lines.extend([
        "",
        f"基座评测 {status['baseline']['phase']}。实际更新投影 {status['projection']['phase']}。",
        "",
    ])
    atomic(RESULTS / "latest_status.md", "\n".join(lines))
    if push:
        paths = [RESULTS / filename for filename in (
            "latest_status.json", "latest_status.md", "experiment_manifest.json"
        )]
        git("add", "--sparse", "--", *(str(p.relative_to(REPO)) for p in paths))
        if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=REPO).returncode:
            git("commit", "-m", label)
        push_branch()


def push_branch():
    historical = Path("/gemini/user/private/RebindEval")
    env = os.environ.copy()
    if historical.is_dir():
        config = subprocess.run(
            ["git", "-C", str(historical), "config", "--local", "--get", "core.sshCommand"],
            capture_output=True, text=True,
        )
        if config.returncode == 0:
            env["GIT_SSH_COMMAND"] = config.stdout.strip()
    git("push", "origin", f"HEAD:refs/heads/{BRANCH}", env=env)
    remote = git("ls-remote", "--exit-code", "origin", f"refs/heads/{BRANCH}", env=env).split()
    if not remote or remote[0] != git("rev-parse", "HEAD").strip():
        raise RuntimeError("GitHub did not confirm the local commit")


def gpu_environment(gpu):
    return {
        **os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "TOKENIZERS_PARALLELISM": "false",
        "WANDB_MODE": "disabled", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    }


def gpu_is_free(gpu):
    output = subprocess.check_output([
        "nvidia-smi", "-i", str(gpu), "--query-gpu=name,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"
    ], text=True).strip().split(",")
    return "H100" in output[0] and int(output[1]) <= 128 and int(output[2]) == 0


def start_job(root, label, stage, args, gpu, item):
    log_dir = root / "logs"
    log_dir.mkdir(exist_ok=True)
    attempt = len(item["attempts"]) + 1
    path = log_dir / f"{label}.{stage}.{attempt}.log"
    entry = {"stage": stage, "started_utc": now(), "status": "running", "log": path.name}
    with path.open("x", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", f"tools.role_followup.lr_{stage}", "--out", str(root), *args],
            stdout=log, stderr=subprocess.STDOUT, cwd=REPO, env=gpu_environment(gpu),
        )
    entry["pid"] = process.pid
    item["attempts"].append(entry)
    item.update(phase="running", stage=stage, gpu=gpu)
    print(f"GPU {gpu} {stage} {label}, attempt {attempt}", flush=True)
    return process


def finish(item, code):
    entry = item["attempts"][-1]
    success = code == 0
    entry.update(ended_utc=now(), exit_code=code, status="complete" if success else "failed")
    item.update(phase=entry["status"], gpu=None)
    return success


def schedule(root, gpus, push):
    if not (root / "experiment_manifest.json").is_file():
        raise RuntimeError("Run prepare first")
    status_path = root / "status.json"
    jobs = load(status_path) if status_path.exists() else initial_status()
    for item in [jobs["baseline"], *jobs["jobs"].values(), jobs["projection"]]:
        if item["phase"] == "running":
            last = item["attempts"][-1]
            if Path(f"/proc/{last['pid']}").exists():
                raise RuntimeError(f"Worker {last['pid']} is still active")
            last.update(status="interrupted", ended_utc=now())
            item.update(phase="pending", gpu=None)
    active = {}
    pending = [arm for arm in ARMS if jobs["jobs"][arm]["phase"] not in ("complete", "failed")]
    if jobs["baseline"]["phase"] == "pending":
        pending.append("baseline")
    last_push_attempt = 0.0
    save(status_path, jobs)

    while pending or active:
        for gpu, (arm, proc) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            del active[gpu]
            item = jobs["baseline"] if arm == "baseline" else jobs["jobs"][arm]
            stage = item["stage"]
            good = finish(item, code)
            print(f"GPU {gpu} {stage} {arm} exited {code}", flush=True)
            if good and stage == "train":
                item["phase"] = "pending"
                pending.insert(0, arm)
            elif not good and sum(a["stage"] == stage for a in item["attempts"]) < 2:
                item["phase"] = "pending"
                pending.insert(0, arm)
        for gpu in gpus:
            if not pending or gpu in active or not gpu_is_free(gpu):
                continue
            arm = pending.pop(0)
            item = jobs["baseline"] if arm == "baseline" else jobs["jobs"][arm]
            if arm == "baseline":
                stage, args = "eval", ["--baseline"]
            elif any(a["stage"] == "train" and a["status"] == "complete" for a in item["attempts"]):
                stage, args = "eval", ["--arm", arm]
            else:
                spec = ARMS[arm]
                stage, args = "train", [
                    "--rotation", str(spec["rotation"]), "--lr", spec["lr"], "--power", spec["power"]
                ]
            active[gpu] = (arm, start_job(root, arm, stage, args, gpu, item))
        save(status_path, jobs)
        for batch in range(1, 5):
            if batch in jobs["published_batches"]:
                continue
            members = [jobs["jobs"][arm] for arm in ARMS if ARMS[arm]["batch"] == batch]
            if all(job["phase"] in ("complete", "failed") for job in members):
                if push and time.monotonic() - last_push_attempt < 20:
                    continue
                jobs["published_batches"].append(batch)
                try:
                    publish(root, jobs, f"Update Spectral LR control batch {batch} status", push)
                except (subprocess.SubprocessError, RuntimeError) as error:
                    jobs["published_batches"].remove(batch)
                    save(status_path, jobs)
                    last_push_attempt = time.monotonic()
                    print(f"Progress push will be retried: {error}", flush=True)
        if pending or active:
            time.sleep(5)
    if push and len(jobs["published_batches"]) != len(BATCHES):
        publish(root, jobs, "Update Spectral LR control training and evaluation status", push)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "status", "run", "push"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    root = args.out.resolve()
    if args.action == "prepare":
        prepare(root)
    elif args.action == "status":
        status = root / "status.json"
        publish(root, load(status) if status.exists() else initial_status(),
                "Record Spectral LR control status", args.publish)
    elif args.action == "push":
        push_branch()
    else:
        if len(set(args.gpus)) != len(args.gpus):
            raise ValueError("GPU IDs must be distinct")
        with (root / "queue.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            schedule(root, args.gpus, args.publish)


if __name__ == "__main__":
    main()
