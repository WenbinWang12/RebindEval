"""Run the prepared dual-query study inside one authorized eight-H100 allocation.

Only the first wave of calibration uses all eight devices. The original launcher
handles the remaining work at reduced concurrency for a 256 GiB host.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from types import SimpleNamespace

if __package__:
    from . import dual_aux as aux
else:
    import dual_aux as aux


def one_calibration(root, model, queue, kind, token):
    import worker  # From the prepared source tree installed by aux.frozen.
    args = SimpleNamespace(root=root, model=model, microbatch=queue.dp.MICRO,
                           eval_batch_size=queue.dp.EVAL_BATCH)

    def claim(root, kind, gpu):
        job = queue.advance(root, kind, gpu)
        if job:
            aux.check(job["mode"] == "tune", "First wave must only run calibration")
        return job

    job = worker.run_one(args, kind, token, claim=claim, script="dual_train.py")
    aux.check(job or (root / "STOP").exists(), "No calibration claim. Inspect queue flags and free disk.")


def first_wave(root, tokens):
    def start(token):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=token)
        cmd = [sys.executable, "-Bu", str(Path(__file__).resolve()), str(root), "--one-calibration"]
        try:
            subprocess.run(cmd, env=env, check=True)
        except (OSError, subprocess.CalledProcessError):
            (root / "PAUSE").touch()
            raise

    with ThreadPoolExecutor(max_workers=len(tokens)) as pool:
        list(pool.map(start, tokens))


def launch(root, queue, tokens, parallel):
    runs = root / "runs"
    aux.check(not (root / "reporting.json").exists(), "Check whether reporting is active")
    for d in runs.iterdir():
        if d.is_dir():
            aux.check((d / "COMPLETE.json").is_file() and not (d / "FAILED.json").exists(),
                      f"Inspect active or interrupted claim {d} before resuming")
    if not any(runs.iterdir()):
        print("Starting eight single-trajectory calibration workers", flush=True)
        first_wave(root, tokens)
        if (root / "STOP").exists():
            return
        aux.check(len(list(runs.glob("cal_*/COMPLETE.json"))) == 8, "Incomplete first wave")
    if (root / "STOP").exists():
        return
    aux.check(not (root / "PAUSE").exists(), "Check PAUSE and run logs")
    print(f"Continuing the frozen queue with {parallel} workers", flush=True)
    aux.launch(root, tokens[:parallel])
    if (root / "DONE.json").exists() or not (root / "STOP").exists():
        aux.verify_done(root, queue)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--parallel", type=int, choices=range(1, 5), default=4,
                   help="Maximum concurrent trajectories after the first calibration wave")
    phase = p.add_mutually_exclusive_group()
    phase.add_argument("--check", action="store_true", help="Validate the prepared run on CPU only")
    phase.add_argument("--one-calibration", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    root = args.root.resolve()
    queue, model = aux.frozen(root)
    queue.init(root, model)
    if not args.one_calibration:
        aux.base_model(root, model)
    if args.check:
        queue.status(root)
        print("PREPARED_RUN_VERIFIED", aux.PROTOCOL)
        return
    if (root / "DONE.json").exists():
        return aux.verify_done(root, queue)
    aux.check(socket.gethostname().split(".")[0] not in queue.CARDS, "Use the OSU queue on OSU hosts")
    aux.check(not any((root / name).exists() for name in ("PAUSE", "STOP")), "Queue paused or stopped")
    aux.check(shutil.disk_usage(root).free >= 8 * 2**30, "Less than 8 GiB free")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    cuda = torch.cuda
    tokens = aux.devices(cuda, 1 if args.one_calibration else 8, os.environ.get("CUDA_VISIBLE_DEVICES"))
    if args.one_calibration:
        return one_calibration(root, model, queue, cuda.get_device_name(0), tokens[0])
    import fcntl
    with (root / ".gemini.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(root, queue, tokens, args.parallel)


if __name__ == "__main__":
    main()
