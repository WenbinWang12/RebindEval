"""Recompute, verify, bundle and publish the Spectral LR control deliverables."""
from __future__ import annotations

import argparse
import fcntl
import math
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from . import lr_control as control, lr_eval, lr_report, lr_verify, report, sources

TERMINAL = ("complete", "failed")


def complete_arms(root):
    return [
        arm for arm in control.ARMS
        if (root / "arms" / arm / "run_manifest.json").is_file()
    ]


def wait_for_queue(root, interval=20):
    while True:
        with (root / "queue.lock").open("a") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                status = control.load(root / "status.json")
                jobs = [*status["jobs"].values(), status["baseline"]]
                if all(record["phase"] in TERMINAL for record in jobs):
                    return status
                raise RuntimeError("Queue stopped with unfinished jobs. Resume lr_control run first.")
        time.sleep(interval)


def project(root, status, gpu):
    item = status["projection"]
    candidates = complete_arms(root)
    if not candidates:
        item["phase"] = "failed"
        item["reason"] = "No final training checkpoints were produced"
        return
    if item["phase"] == "complete" and (root / "projection.json.gz").exists():
        return
    if item["phase"] == "running":
        previous = item["attempts"][-1]
        if Path(f"/proc/{previous['pid']}").exists():
            raise RuntimeError("A projection worker is already running")
        previous.update(status="interrupted", ended_utc=control.now())
    with Path(f"/tmp/rr_surface_gpu{gpu}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not control.gpu_is_free(gpu):
            raise RuntimeError(f"GPU {gpu} is not free for final projection")
        for _ in range(2):
            args = [token for arm in candidates for token in ("--arm", arm)]
            process = control.start_job(root, "all-finished", "projection", args, gpu, item)
            control.save(root / "status.json", status)
            if control.finish(item, process.wait()):
                break
    control.save(root / "status.json", status)


def audit_checkpoints(root, target):
    frozen = control.load(root / "experiment_manifest.json")
    result, streams = {}, {}
    for arm, treatment in control.ARMS.items():
        arm_dir = root / "arms" / arm
        completed = arm_dir / "run_manifest.json"
        receipt = control.load(completed) if completed.is_file() else None
        if receipt is not None:
            recipe = receipt["recipe"]
            expected = {
                **frozen["training"],
                "rotation": treatment["rotation"],
                "main_lr": float(treatment["lr"]),
                "spectral_power": float(treatment["power"]),
                "evaluation_steps": list(control.EVAL_STEPS),
                "base": frozen["base"],
            }
            schedule = f"schedules/schedule_k{treatment['rotation']}_s{control.ORDER_SEED}.jsonl"
            expected["schedule_sha256"] = frozen["fixed_data_sha256"][schedule]
            if receipt["status"] != "pass" or receipt["arm"] != arm or any(
                recipe[key] != value for key, value in expected.items()
            ):
                raise ValueError(f"Completion receipt changed the registered treatment: {arm}")
            actual = receipt["actual_consumption"]
            if (
                actual["committed_events"] != frozen["training"]["steps"] * 64
                or sources.sha(arm_dir / "actual_consumption.jsonl") != actual["sha256"]
            ):
                raise ValueError(f"Incomplete or inconsistent consumption ledger: {arm}")
            stream = actual["actual_stream_sha256"]
            if streams.setdefault(treatment["rotation"], stream) != stream:
                raise ValueError(f"Training streams differ in rotation {treatment['rotation']}")
            rows = lr_report.read_lines(arm_dir / "metrics.jsonl")
            if len(rows) != frozen["training"]["steps"]:
                raise ValueError(f"Incorrect count of training metrics: {arm}")
            for index, row in enumerate(rows):
                scale = ((index + 1) / 48 if index < 48 else
                         0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (index - 48) / (682 - 48))))
                if row["step"] != index + 1 or any(
                    not math.isclose(row[field], scale * recipe[field], rel_tol=1e-12, abs_tol=1e-15)
                    for field in ("main_lr", "aux_lr")
                ):
                    raise ValueError(f"Actual learning-rate sequence differs: {arm}/{index + 1}")
        entries = {}
        for step in control.EVAL_STEPS:
            path = arm_dir / f"step-{step:04d}"
            if path.is_dir():
                digest = lr_eval.checkpoint_digest(path, step)
                evaluation = arm_dir / "eval" / f"step-{step:04d}.json.gz"
                if evaluation.is_file():
                    if report.load(evaluation)["checkpoint_sha256"] != digest:
                        raise ValueError(f"Weight and evaluation hashes differ: {arm}/{step}")
                entries[str(step)] = {"sha256": digest, "evaluated": evaluation.is_file()}
        if receipt is not None and {
            str(checkpoint["step"]): checkpoint["sha256"] for checkpoint in receipt["checkpoints"]
        } != {step: record["sha256"] for step, record in entries.items()}:
            raise ValueError(f"Saved weights differ from completed training receipt: {arm}")
        result[arm] = entries
    control.save(target, result)
    return sum(len(records) for records in result.values()), streams


def archive(root, dest):
    temp = dest.with_suffix(".zip.part")
    total = 0
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as bundle:
        for path in sorted(control.RESULTS.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(control.REPO))
                total += 1
        for path in sorted((control.REPO / "tools/role_followup").glob("lr_*.py")):
            bundle.write(path, path.relative_to(control.REPO))
        for path in sorted((control.REPO / "tools/role_followup").glob("test_lr_*.py")):
            bundle.write(path, path.relative_to(control.REPO))
        prereg = Path("tools/role_followup/SPECTRAL_LR_ANALYSIS.md")
        bundle.write(control.REPO / prereg, prereg)
        for path in sorted(root.rglob("*")):
            if (
                path.is_file() and not path.name.startswith(".")
                and (path.suffix in (".log", ".json", ".jsonl") or path.name.endswith(".json.gz"))
            ):
                bundle.write(path, Path("run") / path.relative_to(root))
        bundle.writestr("GIT_COMMIT.txt", control.git("rev-parse", "HEAD"))
    with zipfile.ZipFile(temp) as bundle:
        if bundle.testzip() is not None:
            raise RuntimeError("Results ZIP failed integrity check")
    temp.replace(dest)
    print(f"Verified archive {dest} with {total} reported files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--zip", type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    with (root / "finish.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = wait_for_queue(root)
        project(root, status, args.gpu)
        control.publish(root, status, "Record Spectral LR control projection status", False)
        n_checkpoints, streams = audit_checkpoints(root, control.RESULTS / "checkpoint_hashes.json")
        prior = control.REPO / "results/spectral_delta_kappa_20261227/raw/300m-adamw.json.gz"
        summary = lr_report.render(root, control.RESULTS, prior)
        audit = lr_verify.verify(control.RESULTS)
        audit["checkpoint_weights_rehashed"] = n_checkpoints
        audit["rotation_consumption_sha256"] = {str(key): value for key, value in streams.items()}
        control.save(control.RESULTS / "verification.json", audit)
        print(summary["completion"], audit, flush=True)

        if args.publish:
            subprocess.run([sys.executable, "-m", "unittest", "discover", "-s",
                            "tools/role_followup"], cwd=control.REPO, check=True)
            git_stage = ["tools/role_followup/lr_*.py", "tools/role_followup/test_lr_*.py",
                         "tools/role_followup/SPECTRAL_LR_ANALYSIS.md",
                         str(control.RESULTS.relative_to(control.REPO))]
            control.git("add", "--sparse", "--", *git_stage)
            control.git("diff", "--cached", "--check")
            if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=control.REPO).returncode:
                control.git("commit", "-m", "Publish Spectral fixed-LR control results")
        archive(root, args.zip.resolve())
        if args.publish:
            control.push_branch()


if __name__ == "__main__":
    main()
