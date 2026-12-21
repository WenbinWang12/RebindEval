"""Coordinate the five-pass experiment on a shared Linux filesystem."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import random

HERE = Path(__file__).resolve().parent
ARMS = ("adamw", "muon")
RATES = dict(adamw=(1e-6, 3e-6, 1e-5, 3e-5, 1e-4),
             muon=(3e-5, 1e-4, 3e-4, 1e-3, 3e-3))
TUNE_SEED = 20261222
HOST = socket.gethostname()


def read(path):
    return json.loads(path.read_bytes())


def write(path, record):
    tmp = path.with_suffix(f".{HOST}.{os.getpid()}.partial")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def tune(arm, i):
    return dict(name=f"tune_{arm}_{i}", mode="tune", optimizer=arm,
                seed=TUNE_SEED, first="A", lr=RATES[arm][i], smoke=False)


def sweep():
    return [tune(arm, i) for i in (2, 1, 3) for arm in ARMS]


def checks():
    return [dict(tune(arm, 2), mode="formal", name="smoke_"+arm, smoke=True) for arm in ARMS]


def formal(selected):
    return [dict(name=f"formal_{first}_{arm}", mode="formal", optimizer=arm,
                 seed=TUNE_SEED+1+i, first=first, lr=selected[arm], smoke=False)
            for i, first in enumerate("ABCDE") for arm in ARMS]


def missing(root, jobs):
    pending = []
    for job in jobs:
        path = root / "runs" / job["name"] / "COMPLETE.json"
        if not path.exists():
            pending.append(job)
            continue
        finished = read(path)
        steps = 3 if job["smoke"] else (500 if job["mode"] == "tune" else 580)
        if (any(finished[k] != v for k, v in job.items() if k != "name")
                or finished["steps"] != steps or not 0 <= finished["dev_accuracy"] <= 1
                or not 0 <= finished["dev_nll"] < math.inf):
            raise ValueError(f"Invalid completion record in {path}")
    return pending


def choose(root, jobs):
    scores = {}
    for job in jobs:
        result = read(root / "runs" / job["name"] / "COMPLETE.json")
        scores[job["lr"]] = (-result["dev_accuracy"], result["dev_nll"], job["lr"])
    return min(scores, key=scores.get)


def plan(root):
    for stage, jobs in (("smoke", checks()), ("sweep", sweep())):
        todo = missing(root, jobs)
        if todo:
            return stage, todo, {}
    extra = []
    for arm in ARMS:
        center = choose(root, [tune(arm, i) for i in (1, 2, 3)])
        idx = RATES[arm].index(center)
        if idx != 2:
            extra.append(tune(arm, 0 if idx == 1 else 4))
    todo = missing(root, extra)
    if todo:
        return "extend", todo, {}
    rates = {arm: choose(root, [j for j in sweep()+extra if j["optimizer"] == arm])
             for arm in ARMS}
    todo = missing(root, formal(rates))
    return ("formal" if todo else "report"), todo, rates


def source_hashes():
    files = [HERE / f for f in ("mathdata.py", "gsm8k_split.csv", "train.py", "evaluation.py",
                                 "worker.py", "report.py")]
    files += [HERE.parent / "open_adamw_vt/train.py", HERE.parent / "e4f_code/vartrace/reuse/optim.py"]
    return {p.relative_to(HERE.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files}


@contextmanager
def locked(path):
    """Atomic mkdir also works on NFS mounts with unreliable network file locks."""
    start = time.monotonic()
    while True:
        try:
            path.mkdir()
            break
        except FileExistsError:
            if time.monotonic() - start > 300:
                raise TimeoutError(f"Check whether {path}/owner.json is still active")
            time.sleep(random.uniform(0.15, 0.8))
    try:
        write(path / "owner.json", dict(host=HOST, pid=os.getpid(), time=time.time()))
        yield
    finally:
        (path / "owner.json").unlink(missing_ok=True)
        path.rmdir()


def init(root):
    (root / "runs").mkdir(exist_ok=True, parents=True)
    (root / "logs").mkdir(exist_ok=True)
    protocol = dict(code=source_hashes(), smoke=checks(), grid=sweep(),
                    seeds={g:TUNE_SEED+1+i for i, g in enumerate("ABCDE")},
                    boundary="one adjacent rate per optimizer if an edge wins", rates=RATES)
    with locked(root / ".coord.lock"):
        path = root / "protocol.json"
        if not path.exists():
            write(path, protocol)
        elif read(path) != json.loads(json.dumps(protocol)):
            raise ValueError("Protocol or source changed. Use a separate output directory.")


def done(root):
    return (root / "DONE.json").exists() or (root / "STOP").exists()


def advance(root, kind=None, gpu=None):
    """Serialize only the short planning transaction and final CPU audit."""
    with locked(root / ".coord.lock"):
        if done(root) or (root / "PAUSE").exists():
            return None
        stage, todo, rates = plan(root)
        if rates and not (root / "selected.json").exists():
            write(root / "selected.json", rates)
        if stage == "report":
            subprocess.run([sys.executable, str(HERE / "report.py"), str(root)], check=True)
            result = read(root / "report.json")
            if result["learning_rates"] != rates or result["pairs"] != 5:
                raise ValueError("Report disagrees with the validation decisions")
            write(root / "DONE.json", dict(time=time.time(), rates=rates, pairs=5))
            return None
        if kind is None:
            return None
        for job in todo:
            folder = root / "runs" / job["name"]
            if folder.exists():
                continue
            if stage == "formal":
                # Keep both optimizers of a formal pair on the same GPU model.
                binding = root / ("gpu_type_" + job["first"] + ".json")
                if binding.exists() and read(binding)["type"] != kind:
                    continue
                if not binding.exists():
                    write(binding, {"type": kind})
            try:
                folder.mkdir()
            except FileExistsError:
                continue
            write(folder / "claim.json", dict(job=job, time=time.time(), host=HOST, pid=os.getpid(),
                                              gpu=gpu, gpu_type=kind))
            return job
        return None


def query(gpu, fields):
    return subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-"+fields,
                                    "--format=csv,noheader,nounits"], text=True, timeout=15).strip()


def idle(gpu):
    memory, busy = query(gpu, "gpu=memory.used,utilization.gpu").split(",")
    return int(memory) < 200 and int(busy) == 0 and not query(gpu, "compute-apps=pid")


def run_one(args, kind, gpu, lock=None):
    root = args.root
    job = advance(root, kind, gpu)
    if not job:
        return None
    out = root / "runs" / job["name"]
    command = [sys.executable, "-u", str(HERE / "train.py"), "--data-dir", str(root / "data"),
               "--model", str(args.model), "--out-dir", str(out),
               "--microbatch", str(args.microbatch), "--eval-batch-size", str(args.eval_batch_size)]
    for key in ("mode", "optimizer", "seed", "first", "lr"):
        command.extend(["--"+key, str(job[key])])
    if job["smoke"]:
        command.append("--smoke")
    print(time.ctime(), "START", job["name"], kind, gpu, flush=True)
    env = os.environ.copy()
    if lock is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    with (out / "run.log").open("x") as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                pass_fds=() if lock is None else (lock.fileno(),))
    print(time.ctime(), "EXIT", job["name"], result.returncode, flush=True)
    if result.returncode or missing(root, [job]):
        write(out / "FAILED.json", dict(exit_code=result.returncode, time=time.time()))
        (root / "PAUSE").touch()
        raise RuntimeError(f"Check {out / 'run.log'} before resuming")
    return job


def watch(args):
    root = args.root
    card = args.idle_gpu
    since = None
    if card is None:
        # In managed allocations never change the GPU mask or inspect other devices.
        import torch
        if torch.cuda.device_count() != 1:
            raise ValueError("Allocate one visible GPU per worker")
        kind = torch.cuda.get_device_name(0)
    heartbeat = root / "logs" / f"{HOST}-{os.getpid()}.json"
    last = None
    def status(state):
        nonlocal last
        if last != state:
            print(time.ctime(), "GPU", card, state, flush=True)
            last = state
        write(heartbeat, dict(time=time.time(), gpu=card, state=state, pid=os.getpid()))
    while not done(root):
        if (root / "PAUSE").exists():
            status("paused")
            if card is None:
                raise RuntimeError("Queue paused")
            time.sleep(30)
            continue
        if card is None:
            status("allocated")
            if not run_one(args, kind, os.environ.get("CUDA_VISIBLE_DEVICES", "0")):
                if plan(root)[0] == "formal" and all((root/"runs"/j["name"]).exists()
                                                     for j in plan(root)[1]):
                    return
                time.sleep(10)
            continue
        job = None
        try:
            if not idle(card):
                since = None
                status("waiting for idle GPU")
            elif since is None or time.monotonic()-since < 60:
                if since is None:
                    since = time.monotonic()
                status("confirming idle GPU")
            else:
                with open(f"/tmp/rr_surface_gpu{card}.lock", "a") as fp:
                    fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    if idle(card):
                        status("checking work")
                        job = run_one(args, query(card, "gpu=name"), query(card, "gpu=uuid"), fp)
                    else:
                        since = None
        except (BlockingIOError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            since = None
            status("waiting for lock or GPU query: "+str(error))
        if job:
            since = None
            advance(root)
        if not done(root):
            time.sleep(15)
    status("finished" if (root/"DONE.json").exists() else "stopped")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--idle-gpu", type=int, help="Only for a permitted physical GPU outside a scheduler")
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    args.root = args.root.resolve()
    if args.status:
        stage, jobs, rates = plan(args.root)
        print(json.dumps(dict(stage="done" if (args.root/"DONE.json").exists() else stage,
                              stopped=(args.root/"STOP").exists(), paused=(args.root/"PAUSE").exists(),
                              selected=rates, pending=[j["name"] for j in jobs],
                              claimed=[j["name"] for j in jobs if (args.root/"runs"/j["name"]).exists()],
                              completed=sorted(p.parent.name for p in args.root.glob("runs/*/COMPLETE.json"))),
                         indent=2))
        return
    if args.model is None:
        parser.error("--model is required")
    args.model = args.model.resolve()
    for path in (args.model/"REVISION", args.root/"data/train.jsonl", args.root/"data/test.jsonl"):
        if not path.is_file():
            raise FileNotFoundError(path)
    for k, v in dict(OMP_NUM_THREADS="4", RAYON_NUM_THREADS="4", HF_HUB_OFFLINE="1",
                     PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True").items():
        os.environ.setdefault(k, v)
    init(args.root)
    watch(args)


if __name__ == "__main__":
    main()
