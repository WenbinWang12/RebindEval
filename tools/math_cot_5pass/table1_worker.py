"""Run the pinned Table 1 GSM8K study on one allocated eight-GPU node."""
import argparse
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from worker import training_loss, write


HERE = Path(__file__).resolve().parent
SIZES = ("130m", "300m", "520m", "1.2b")
ARMS = ("adamw", "muon")
SEEDS = tuple(range(20261223, 20261228))
TUNE_SEED = 20261222
DESIGN_REV = "07d4e451006b5dd79606e907768fcee5753af8f2"
DESIGN_SHA = "4e02ff3f9aa6a81c22a5403edcfb85c7f73e45780dc95cdf18666e29d12b1787"
MAX_EXPANSIONS = 4
HOST = socket.gethostname()
BASES = tuple((size, source) for size in SIZES for source in ARMS)
ENV = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
       "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1",
       "RAYON_NUM_THREADS": "4", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Job:
    stage: str
    size: str
    source: str
    optimizer: str
    lr: float
    seed: int = TUNE_SEED
    index: int = 0

    @property
    def arm(self):
        return f"{self.size}_{self.source}_{self.optimizer}"

    @property
    def run_path(self):
        if self.stage in ("single", "paired"):
            return Path("smoke") / f"{self.stage}_{self.arm}"
        if self.stage == "calibration":
            return Path("calibration") / self.arm / f"index_{self.index:+d}"
        return Path("runs") / f"{self.arm}_{self.seed}"

    @property
    def steps(self):
        return 1 if self.stage == "single" else 500

    @property
    def first(self):
        return "A" if self.seed == TUNE_SEED else "ABCDE"[SEEDS.index(self.seed)]

    @property
    def mode(self):
        return "tune" if self.seed == TUNE_SEED else "formal"

    @property
    def marker(self):
        return "TRAINED.json" if self.stage == "train" else "COMPLETE.json"

    @property
    def failure(self):
        return "EVAL_FAILED.json" if self.stage == "evaluate" else "FAILED.json"


def allocated_gpus():
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
                                  text=True)
    devices = [dict(zip(("index", "uuid", "name"), map(str.strip, row.split(","))))
               for row in raw.splitlines()]
    uuids = set(os.environ.get("NVIDIA_VISIBLE_DEVICES", "").split(","))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        mask = visible.split(",")
        if all(part.startswith("GPU-") for part in mask):
            uuids &= set(mask)
        else:
            raise RuntimeError("Use the scheduler's full GPU UUID mask for this controller")
    selected = [d for d in devices if d["uuid"] in uuids]
    if len(selected) != 8 or any("H100" not in d["name"] for d in selected):
        raise RuntimeError("Expected exactly eight allocated H100 UUIDs in NVIDIA_VISIBLE_DEVICES")
    return selected


def occupied_gpus():
    raw = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
                                  text=True)
    return set(raw.splitlines())


def setup(root, revision, gpus):
    manifest_path = root / "model_manifest.json"
    manifest = read(manifest_path)
    models = {(x["size"], x["pretrain"]): x for x in manifest["models"]}
    if len(models) != len(manifest["models"]) or set(models) != set(BASES):
        raise ValueError("Expected an input receipt for each of the eight pinned base checkpoints")
    design_path = root / "logs" / "DESIGN_VT3_4SCALE.json"
    if sha(design_path) != DESIGN_SHA:
        raise ValueError("VarTrace center-value design hash mismatch")
    centers = read(design_path)["learning_rates"]["values"]
    initial = {}
    for size, source in BASES:
        names = centers[size][source[0].upper()]
        for optimizer in ARMS:
            center = names[optimizer]
            initial[f"{size}_{source}_{optimizer}"] = {i: center * 3.0 ** i for i in (-1, 0, 1)}
    protocol = dict(
        version=1, revision=revision, model_manifest_sha256=sha(manifest_path),
        sizes=SIZES, pretraining_sources=ARMS, optimizers=ARMS, seeds=SEEDS,
        steps=tuple(range(0, 501, 100)), passes=5, train_questions=6400, global_batch=64,
        microbatch=8, eval_batch=64, warmup=10, cosine_end_factor=0.1, aux_lr=3e-5,
        calibration_seed=TUNE_SEED, formal_rotations=dict(zip(SEEDS, "ABCDE")),
        calibration_grid=initial, calibration_factor=3, extensions_per_edge=MAX_EXPANSIONS,
        calibration_criterion="Minimum mean of training losses at steps 491–500; ties to lower LR",
        calibration_center_source=dict(revision=DESIGN_REV, path="designs_4scale/DESIGN_VT3_4SCALE.json",
                                       sha256=DESIGN_SHA),
        data=manifest["data"], runtime=manifest["runtime"], environment=ENV,
        prompt="Question: {question}\nAnswer:\n", eos_token_id=128001,
        parse="greedy, 512 new tokens, strict normalized numeric answer after the last ####",
        eval_policy="Held-out metrics are computed in separate evaluation jobs after formal training. "
                    "Queue and calibration read training records only.",
        compute_policy="AdamW anchor caps plus measured bracketing updates on the other arm",
        smoke="Both fine-tuning optimizers on each 130m source, one update then one 500-update pair",
        retry="A failed command gets one automatic retry; preserve all attempt logs and training artifacts",
        training_code={p.name: sha(p) for p in HERE.glob("*.py") if not p.name.startswith("test_")},
    )
    protocol = json.loads(json.dumps(protocol))
    path = root / "protocol.json"
    if path.exists() and read(path) != protocol:
        raise ValueError("The code, inputs, or protocol differ from the frozen run")
    if not path.exists():
        write(path, protocol)
    allocation = {"host": HOST, "gemini_job": os.getenv("GEMINI_JOB_NAME"), "gpus": gpus}
    write(root / "gpu_mapping.json", allocation)
    return initial, models, manifest


def completion(root, job):
    path = root / job.run_path / job.marker
    if not path.exists():
        return None
    row = read(path)
    expected = dict(size=job.size, pretrain=job.source, optimizer=job.optimizer, seed=job.seed,
                    first=job.first, lr=job.lr, mode=job.mode, steps=job.steps)
    if any(row.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Completion disagrees with the planned job: {path}")
    return row


def tune_score(root, job, record):
    log = root / job.run_path / "metrics.jsonl"
    stat = log.stat()
    score = training_loss(log, stat.st_mtime_ns, stat.st_size)
    if score != record["train_loss_last10_mean"]:
        raise ValueError(f"Training-loss evidence disagrees with its completion: {log}")
    return score


def failed(root, job):
    path = root / job.run_path / job.failure
    return path.is_file() and read(path)["attempt"] >= 2


def smoke_plan(root, initial, models):
    for stage in ("single", "paired"):
        jobs = [Job(stage, "130m", source, arm, initial[f"130m_{source}_{arm}"][0])
                for source in ARMS if models["130m", source]["status"] == "verified" for arm in ARMS]
        if not jobs:
            return "smoke_failed", []
        results = [completion(root, j) for j in jobs]
        retry = [j for j, result in zip(jobs, results) if not result and not failed(root, j)]
        if not all(results):
            return stage if retry else "smoke_failed", retry
        for left, right in zip(results[::2], results[1::2]):
            if left["main_order_sha256"] != right["main_order_sha256"]:
                raise ValueError(f"130m {stage} optimizer pair used different orders")
        if stage == "paired":
            for job, result in zip(jobs, results):
                tune_score(root, job, result)
    return "passed", []


def search(root, initial, size, source, optimizer):
    arm = f"{size}_{source}_{optimizer}"
    center = initial[arm][0]
    lo, hi = -1, 1
    candidates = {}
    scores = {}
    while True:
        pending = []
        for index in range(lo, hi + 1):
            if index in scores:
                continue
            lr = center * 3.0 ** index
            job = Job("calibration", size, source, optimizer, lr, index=index)
            result = completion(root, job)
            row = dict(index=index, lr=lr, path=str(job.run_path))
            if result:
                score = tune_score(root, job, result)
                scores[index] = score
                row.update(status="complete", train_loss_last10_mean=score,
                           order_sha256=result["main_order_sha256"])
            elif failed(root, job):
                row.update(status="failed")
            else:
                pending.append(job)
                row.update(status="pending")
            candidates[index] = row
        entry = dict(status="calibrating", candidates=list(candidates.values()))
        if pending:
            if len(scores) + len(pending) == hi - lo + 1:
                return entry, pending
        if len(scores) != hi - lo + 1:
            return {**entry, "status": "unresolved", "reason": "A calibration candidate failed"}, []
        if len({r["order_sha256"] for r in candidates.values()}) != 1:
            raise ValueError(f"Calibration order changed inside {arm}")
        best = min(scores, key=lambda index: (scores[index], index))
        entry.update(best_index=best, best_train_loss=scores[best])
        if lo < best < hi:
            return {**entry, "status": "locked", "lr": candidates[best]["lr"]}, []
        if best == lo and lo > -1 - MAX_EXPANSIONS:
            lo -= 1
        elif best == hi and hi < 1 + MAX_EXPANSIONS:
            hi += 1
        else:
            return {**entry, "status": "unresolved", "reason": "Minimum still at a grid boundary"}, []


def plan(root, initial, models):
    stage, todo = smoke_plan(root, initial, models)
    error = stage == "smoke_failed"
    training, calibration, evaluating = [], [], []
    rates, status = {}, {}
    for size, source in BASES:
        base_ok = models[size, source]["status"] == "verified"
        for arm in ARMS:
            key = f"{size}_{source}_{arm}"
            status[key] = dict.fromkeys(map(str, SEEDS), "pending")
            if not base_ok:
                rates[key] = dict(status="unresolved", reason="Pinned base files did not verify")
            elif stage == "passed":
                rates[key], jobs = search(root, initial, size, source, arm)
                calibration.extend(jobs)
            else:
                rates[key] = dict(status="pending_smoke")
        keys = [f"{size}_{source}_{arm}" for arm in ARMS]
        for arm, key in zip(ARMS, keys):
            if any(rates[k]["status"] == "unresolved" for k in keys):
                error = True
                status[key] = dict.fromkeys(map(str, SEEDS), "blocked_calibration")
                continue
            if not all(rates[k]["status"] == "locked" for k in keys):
                continue
            for seed in SEEDS:
                args = size, source, arm, rates[key]["lr"], seed
                train, evaluate = Job("train", *args), Job("evaluate", *args)
                if completion(root, evaluate):
                    state = "complete"
                elif failed(root, train) or failed(root, evaluate):
                    error, state = True, "failed"
                elif completion(root, train):
                    evaluating.append(evaluate)
                    state = "trained"
                else:
                    training.append(train)
                    state = "ready"
                status[key][str(seed)] = state
    # Prioritize newly locked formal pairs, then calibration across remaining bases.
    training.sort(key=lambda j: (j.seed, -SIZES.index(j.size), j.source, j.optimizer))
    calibration.sort(key=lambda j: (-SIZES.index(j.size), abs(j.index), j.source, j.optimizer))
    return todo + training + calibration + evaluating, rates, status, stage, error


def log_event(root, event):
    with (root / "logs" / "gpu_jobs.jsonl").open("a", encoding="utf-8") as log:
        print(json.dumps(dict(event, time=time.time(), host=HOST)), file=log, flush=True)


def launch(root, model, dataset, job, gpu, lock_fd):
    out = root / job.run_path
    out.mkdir(parents=True, exist_ok=True)
    marker = out / job.failure
    counter = out / f"{job.stage}.attempt.json"
    attempt = read(counter)["attempt"] + 1 if counter.exists() else 1
    if job.stage != "evaluate" and any((out / name).exists() for name in ("config.json", "metrics.jsonl")):
        archived = root / "attempts" / job.run_path / f"{job.stage}-{time.time_ns()}"
        archived.parent.mkdir(parents=True, exist_ok=True)
        out.rename(archived)
        out.mkdir()
    if marker.exists():
        marker.rename(out / f"{job.stage}.failure.{attempt - 1}.json")
    command = [sys.executable, "-u", str(HERE / "train.py"), "--table1", "--mode", job.mode,
               "--model", model["local_path"], "--model-manifest", str(root / "model_manifest.json"),
               "--data-dir", dataset, "--out-dir", str(out), "--base-size", job.size,
               "--pretrain-source", job.source, "--optimizer", job.optimizer, "--lr", str(job.lr),
               "--seed", str(job.seed), "--first", job.first, "--steps", str(job.steps)]
    if job.stage == "evaluate":
        command.append("--evaluate-only")
    env = dict(os.environ, **ENV)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    log_path = out / f"{job.stage}.{attempt}.log"
    details = dict(stage=job.stage, path=str(job.run_path), attempt=attempt, gpu=gpu, command=command,
                   log=str(log_path), host=HOST)
    write(counter, details)
    with log_path.open("ab", buffering=0) as log:
        process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
    log_event(root, dict(details, event="start", pid=process.pid))
    return process, details


def update(root, name, record):
    path = root / name
    if not path.exists() or read(path) != record:
        write(path, record)


def run(root, revision, initialize):
    devices = allocated_gpus()
    lock_name = hashlib.sha256(os.fsencode(root)).hexdigest()[:16]
    active = {}
    with Path(f"/tmp/rebindeval-table1-{lock_name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initial, models, manifest = setup(root, revision, devices)
        dataset = manifest["data"]["path"]
        while True:
            for gpu, (job, process, details) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                log_event(root, dict(details, event="exit", returncode=code))
                if not completion(root, job):
                    write(root / job.run_path / job.failure, dict(details, returncode=code))
                del active[gpu]
            todo, rates, status, smoke, error = plan(root, initial, models)
            for job, _, _ in active.values():
                if job.mode == "formal":
                    status[job.arm][str(job.seed)] = job.stage + "_running"
            update(root, "calibration_results.json", {"arms": rates})
            update(root, "selected.json", {"arms": {k: {x: v for x, v in r.items() if x != "candidates"}
                                                   for k, r in rates.items()}})
            update(root, "status.json", {"smoke": smoke, "arms": status,
                                         "active": [d for _, _, d in active.values()]})
            if initialize:
                return
            if not active and ((root / "STOP").exists() or not todo):
                if (root / "STOP").exists():
                    return
                report = [sys.executable, str(HERE / "table1_report.py"), str(root)]
                if not error:
                    report.append("--require-complete")
                result = subprocess.run(report, check=False)
                if error or result.returncode:
                    write(root / "FAILED.json", dict(smoke=smoke, arms=status, report_exit=result.returncode))
                else:
                    failed_marker = root / "FAILED.json"
                    if failed_marker.exists():
                        failed_marker.rename(root / "logs" / f"FAILED.{time.time_ns()}.json")
                    write(root / "DONE.json", dict(arms=status, revision=revision, formal_runs=80))
                return
            if not (root / "STOP").exists():
                already = {job.run_path for job, _, _ in active.values()}
                available = [j for j in todo if j.run_path not in already]
                busy = occupied_gpus()
                idle = [d["uuid"] for d in devices if d["uuid"] not in active and d["uuid"] not in busy]
                for job, gpu in zip(available, idle):
                    process, details = launch(root, models[job.size, job.source], dataset, job, gpu, lock.fileno())
                    active[gpu] = job, process, details
            time.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--revision", required=True, help="Git commit of the frozen code")
    parser.add_argument("--initialize", action="store_true", help="Write and check protocol without starting jobs")
    cli = parser.parse_args()
    run(cli.run.resolve(), cli.revision, cli.initialize)
