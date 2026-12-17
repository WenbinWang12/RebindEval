"""Run one worker per permitted GPU. Share claims through the experiment directory."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from lr_select import INITIAL, MODELS, decide, rate_name
from sources import MICROBATCH

HERE = Path(__file__).resolve().parent


@contextmanager
def available(gpu):
    with open(f"/tmp/rr_surface_gpu{gpu}.lock", "a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        def query(field):
            return subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-" + field,
                                           "--format=csv,noheader,nounits"], text=True).strip()
        if int(query("gpu=memory.used")) >= 200 or query("compute-apps=pid"):
            yield False
            return
        os.environ["CUDA_VISIBLE_DEVICES"] = query("gpu=uuid")
        yield True


def jobs(grid, models):
    for model in models:
        todo = {}
        for arm in ("muon", "adamw"):
            decision = decide(grid, model, arm)
            missing = list(decision["missing"])
            if decision["extend_lr"]:
                missing.append(f"{model}_{arm}_{rate_name(decision['extend_lr'])}")
            todo[arm] = missing
        while any(todo.values()):
            for arm, pending in todo.items():
                if pending:
                    yield pending.pop(0)


def run(args):
    root = args.root.resolve()
    grid = root / "grid"
    grid.mkdir(exist_ok=True)
    models = args.models
    for model in models:
        if not (root / "models" / MODELS[model].split("/")[-1] / "REVISION").is_file():
            raise ValueError(f"Missing weights for {model}")
    while True:
        candidates = list(jobs(grid, models))
        if not candidates:
            print("No further jobs", flush=True)
            return
        if not any(not (grid / (key + ".claim")).exists() for key in candidates):
            time.sleep(25)
            continue
        with available(args.gpu) as ok:
            if ok:
                for key in candidates:
                    model, arm, lr = key.split("_")
                    out = grid / key
                    if out.exists():
                        continue
                    try:
                        with (grid / (key + ".claim")).open("x") as marker:
                            json.dump(dict(host=socket.gethostname(), gpu=args.gpu, pid=os.getpid(),
                                           time=time.time()), marker)
                    except FileExistsError:
                        continue
                    repo = MODELS[model].split("/")[-1]
                    options = ["--microbatch", str(MICROBATCH[model])]
                    if model == "qwen7b":
                        options.append("--offload")
                    command = [sys.executable, "-u", str(HERE / "train.py"), "--model", str(root / "models" / repo),
                               "--data-dir", str(args.data_dir), "--out-dir", str(out), "--optimizer", arm,
                               "--lr", lr, "--no-save-weights", "--with-val", "--quick-step", "0", *options]
                    print(time.ctime(), "start", key, flush=True)
                    with (grid / (key + ".log")).open("x") as log:
                        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                    print(time.ctime(), "exit", key, result.returncode, flush=True)
                    if result.returncode or not (out / "COMPLETE.json").is_file():
                        (grid / (key + ".FAILED")).write_text(str(result.returncode))
                    break
        time.sleep(15 if not ok else 2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("gpu", type=int)
    ap.add_argument("models", nargs="+", choices=MODELS)
    run(ap.parse_args())
