"""Keep the registered queue and final verification running after worker loss."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from . import lr_control as control

TERMINAL = ("complete", "failed")


def wait_or_recover(root, gpus, push):
    while True:
        with (root / "queue.lock").open("a") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                status = control.load(root / "status.json")
                if all(
                    entry["phase"] in TERMINAL
                    for entry in [*status["jobs"].values(), status["baseline"]]
                ):
                    return
                active_workers = [
                    entry["attempts"][-1]["pid"]
                    for entry in [*status["jobs"].values(), status["baseline"]]
                    if entry["phase"] == "running"
                ]
                if not any(Path(f"/proc/{pid}").exists() for pid in active_workers):
                    print("Resuming the interrupted training/evaluation queue", flush=True)
                    try:
                        control.schedule(root, gpus, push)
                    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                        print(f"Queue error: {error}", flush=True)
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    root = args.out.resolve()
    with (root / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        wait_or_recover(root, args.gpus, args.publish)
        extras = ["--publish"] if args.publish else []
        subprocess.run(
            [sys.executable, "-u", "-m", "tools.role_followup.lr_finish",
             "--out", str(root), "--gpu", str(args.gpus[0]), "--zip", str(args.zip.resolve()), *extras],
            cwd=control.REPO, check=True,
        )


if __name__ == "__main__":
    main()
