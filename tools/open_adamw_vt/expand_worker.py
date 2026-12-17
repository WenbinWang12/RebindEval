"""Run the wider grid and fixed-rate replication on idle allocated GPUs."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from grid_worker import available, jobs
from lr_select import decide, rate_name
from sources import MODELS, MICROBATCH, ORIGINAL


HERE = Path(__file__).resolve().parent
HOST = socket.gethostname()
ARMS = ("adamw", "muon")


def pending(root, model):
    grid = root / "grid"
    base = model + "_base"
    if not (grid / base / "COMPLETE.json").exists():
        yield grid, base
        return
    yield from ((grid, key) for key in jobs(grid, [model]))
    decisions = {arm: decide(grid, model, arm) for arm in ARMS}
    if all(d["final"] for d in decisions.values()):
        for arm, decision in decisions.items():
            key = decision["best_cell"]
            if not (root / "replicate" / key / "COMPLETE.json").exists():
                yield root / "replicate", key


def next_jobs(root, models):
    for model in models:
        identity = root / "hosts" / model
        if identity.exists() and identity.read_text().strip() != HOST:
            continue
        for folder, key in pending(root, model):
            # The original grid workers own every k0 job, including extensions.
            if model in ORIGINAL and folder.name == "grid":
                continue
            if not (folder / (key + ".claim")).exists() and not (folder / key).exists():
                yield folder, key


def claim(root, folder, key, gpu):
    identity = root / "hosts" / key.split("_")[0]
    try:
        with identity.open("x") as f:
            f.write(HOST + "\n")
    except FileExistsError:
        if identity.read_text().strip() != HOST:
            return False
    try:
        with (folder / (key + ".claim")).open("x") as f:
            json.dump(dict(host=HOST, gpu=gpu, uuid=os.environ["CUDA_VISIBLE_DEVICES"],
                           pid=os.getpid(), time=time.time()), f)
    except FileExistsError:
        return False
    return True


def launch(root, data, folder, key):
    model = key.split("_")[0]
    repo = MODELS[model][0].split("/")[-1]
    baseline = key.endswith("_base")
    program = "baseline.py" if baseline else "train.py"
    command = [sys.executable, "-u", str(HERE / program), "--model", str(root / "models" / repo),
               "--data-dir", str(data), "--out-dir", str(folder / key)]
    if not baseline:
        _, arm, lr = key.split("_")
        command.extend(["--optimizer", arm, "--lr", lr, "--no-save-weights", "--quick-step", "0",
                        "--microbatch", str(MICROBATCH[model])])
        if model == "qwen7b":
            command.append("--offload")
        if folder.name == "grid":
            command.append("--with-val")
        else:
            command.extend(["--rotation", "2", "--seed", "20261021"])
    print(time.ctime(), "start", folder.name, key, flush=True)
    with (folder / (key + ".log")).open("x") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode or not (folder / key / "COMPLETE.json").exists():
        (folder / (key + ".FAILED")).write_text(str(result.returncode))
    print(time.ctime(), "exit", folder.name, key, result.returncode, flush=True)


def run(args):
    root = args.root.resolve()
    for name in ("hosts", "grid", "replicate"):
        (root / name).mkdir(exist_ok=True)
    for model in args.models:
        repo, rev = MODELS[model]
        if (root / "models" / repo.split("/")[-1] / "REVISION").read_text().strip() != rev:
            raise ValueError(f"Missing pinned weights for {model}")
        if model in ORIGINAL:
            base = root / "grid" / (model + "_base")
            if not (base / "COMPLETE.json").is_file():
                raise ValueError(f"Run the original baseline first for {model}")
            expected = json.loads((base / "config.json").read_text())["gpu"]
            actual = subprocess.check_output(["nvidia-smi", "-i", str(args.gpu),
                "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
            if expected != actual:
                raise ValueError(f"Expected {expected} for {model}, found {actual}")
    print(time.ctime(), "queue ready", args.models, "GPU", args.gpu, flush=True)
    deadline = time.monotonic() + args.hours * 3600
    while time.monotonic() < deadline:
        if not next(next_jobs(root, args.models), None):
            active = [m for m in args.models if not (root / "hosts" / m).exists()
                      or (root / "hosts" / m).read_text().strip() == HOST]
            if not any(next(pending(root, m), None) for m in active):
                print(time.ctime(), "No more runs for this host", flush=True)
                return
            time.sleep(30)
            continue
        with available(args.gpu) as ok:
            if ok:
                for folder, key in next_jobs(root, args.models):
                    if claim(root, folder, key, args.gpu):
                        launch(root, args.data_dir.resolve(), folder, key)
                        break
        time.sleep(3 if ok else 15)
    raise SystemExit("Worker reached the time limit, inspect grid and replicate for incomplete runs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("data_dir", type=Path)
    p.add_argument("gpu", type=int)
    p.add_argument("models", nargs="+", choices=MODELS)
    p.add_argument("--hours", type=float, default=24)
    run(p.parse_args())
