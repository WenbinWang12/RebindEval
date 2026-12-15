"""Run one RR-surface-v5 scale-study cell on a claimed host/GPU: train (682 updates, TF32 matmuls, weights at the
registered evaluation steps) and score the cell's worker_eval_steps (the final step; the remaining steps are
scored later by surface_eval_scale.py); scored weights are deleted. W&B runs offline where the campaign says so.
Never restarts an incomplete run directory; evaluation is idempotent per step.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

DEFER = 75   # GPU taken between the driver's probe and launch: the driver re-queues the cell


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def save(p, value):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, p)


def training_complete(run, steps):
    path = run / "run_manifest.json"
    if not path.is_file():
        return False
    manifest = read(path)
    actual = read(run / "ACTUAL_CONSUMPTION.json")
    return (manifest.get("status") == "pass" and manifest.get("steps") == steps
            and actual["committed_events"] == steps * 64 and manifest["actual_consumption"] == actual)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--host-class", required=True)
    args = ap.parse_args()
    campaign = read(args.campaign)
    cell = next(c for c in campaign["cells"] if c["id"] == args.cell)
    host = campaign["hosts"][args.host_class]
    if socket.gethostname() != host["hostname"] or args.gpu not in host["gpus"]:
        raise ValueError("Host or GPU outside the registered allocation")
    claim = read(Path(campaign["report_root"]) / "claims" / f"{cell['unit']}.json")
    if claim["host_class"] != args.host_class or claim["hostname"] != socket.gethostname():
        raise ValueError("Unit is claimed by a different host; pairs must stay on one host type")
    root = Path(campaign["root"])
    code = Path(__file__).parent
    report = Path(campaign["report_root"])
    state_dir = report / "workers" / cell["id"]
    state_dir.mkdir(parents=True, exist_ok=True)
    with (state_dir / "worker.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        for entry in campaign["code_files"] + campaign["data_files"]:
            if sha(entry["path"]) != entry["sha256"]:
                raise ValueError(f"Frozen input changed: {entry['path']}")
        gate = read(campaign["gate_path"])
        if gate["status"] != "pass" or gate["campaign_sha256"] != sha(args.campaign):
            raise ValueError("Execution gate not passed for this exact campaign")
        for entry in gate["evidence"]:
            if sha(entry["path"]) != entry["sha256"]:
                raise ValueError("Gate evidence changed")
        info = subprocess.check_output([
            "nvidia-smi", f"--id={args.gpu}", "--query-gpu=uuid,memory.used,memory.total",
            "--format=csv,noheader,nounits"], text=True).strip().split(", ")
        if int(info[1]) > 1024:
            print(f"GPU {args.gpu} became occupied before launch; deferring", flush=True)
            sys.exit(DEFER)
        # Host-local lock held for the whole cell: our own concurrent drivers never share a GPU.
        gpu_lock = open(f"/tmp/rr_surface_gpu{args.gpu}.lock", "a")
        try:
            fcntl.flock(gpu_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"GPU {args.gpu} is held by another of our jobs; deferring", flush=True)
            sys.exit(DEFER)
        env = os.environ.copy()
        env.pop("_WANDB_SERVICE", None)
        env.update({
            "CUDA_VISIBLE_DEVICES": str(args.gpu), "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TRANSFORMERS_OFFLINE": "1", "WANDB_MODE": campaign.get("wandb_mode", "online"),
            "WANDB_ENTITY": campaign["wandb_entity"], "WANDB_PROJECT": campaign["wandb_project"],
            "WANDB_RUN_ID": cell["id"] + "-train", "WANDB_NAME": cell["id"] + "-train",
            "WANDB_RUN_GROUP": campaign["wandb_group"],
        })
        if not env["WANDB_ENTITY"]:
            del env["WANDB_ENTITY"]   # none given: wandb uses the default entity of the account
        if env["WANDB_MODE"] == "online":
            env["WANDB_API_KEY"] = (root / ".wandb_api_key").read_text().strip()
        for key, sub in {
            "HF_HOME": "cache/huggingface", "WANDB_DIR": "wandb/rr_surface_v4",
            "WANDB_CACHE_DIR": "wandb_cache", "WANDB_DATA_DIR": "wandb_data",
            "WANDB_CONFIG_DIR": "wandb_config", "TMPDIR": "tmp/rr_surface_v4",
        }.items():
            p = root / sub
            p.mkdir(parents=True, exist_ok=True)
            env[key] = str(p)
        run = Path(cell["run_dir"])
        data = Path(campaign["data_root"])
        steps, horizon = cell["steps"], cell["schedule_total_steps"]
        command = [
            sys.executable, str(code / "train_surface.py"),
            "--surface-manifest", str(data / "manifest.json"),
            "--expected-source-manifest", campaign["source_manifest_path"],
            "--checkpoint", cell["source_path"], "--train", campaign["train_path"],
            "--dev", campaign["dev_path"], "--schedule", str(data / cell["schedule"]),
            "--distribution", "balanced", "--source", cell["source"], "--optimizer", cell["optimizer"],
            "--main-lr", str(cell["main_lr"]), "--aux-lr", str(cell["aux_lr"]),
            "--steps", str(steps), "--schedule-total-steps", str(horizon), "--warmup-steps", "48",
            "--global-batch-size", "64", "--microbatch-size", str(host["microbatch"]), "--seed", "20261022",
            "--scope", "development" if steps == horizon else "smoke", "--wandb", "--skip-generation",
            "--out-dir", str(run), "--gradient-clip", "1.0", "--weight-decay", "0",
            "--save-steps", str(steps), "--weight-steps", ",".join(map(str, cell["eval_steps"])),
            "--matmul-precision", cell["matmul_precision"],
        ]
        if cell.get("muon_components", "all") != "all":
            command += ["--muon-components", cell["muon_components"],
                        "--adamw-hidden-lr", str(cell["adamw_hidden_lr"])]
        if cell["optimizer"] == "spectral":
            command += ["--spectral-power", str(cell["spectral_power"]),
                        "--spectral-anneal-steps", str(cell["spectral_anneal_steps"])]
        if cell["optimizer"] == "switch":
            command += ["--switch-step", str(cell["switch_step"]), "--switch-adamw-lr", str(cell["switch_adamw_lr"])]
        status_path = state_dir / "STATUS.json"
        previous = read(status_path) if status_path.exists() else {}
        attempt = int(previous.get("attempt", 0)) + 1
        state = {"status": "running", "cell": cell["id"], "attempt": attempt, "pid": os.getpid(),
                 "host": socket.gethostname(), "host_class": args.host_class, "gpu": args.gpu,
                 "gpu_uuid": info[0], "microbatch": host["microbatch"],
                 "campaign_sha256": sha(args.campaign), "started": time.time(), "stages": [],
                 "previous_attempts": previous.get("previous_attempts", []) +
                 ([{k: previous.get(k) for k in ("attempt", "status", "error", "stages")}] if previous else [])}
        save(status_path, state)
        try:
            stages = []
            if training_complete(run, steps):
                state["stages"].append({"stage": "train", "returncode": 0, "seconds": 0.0,
                                        "reused_complete_training": True})
            elif run.exists():
                raise FileExistsError("Incomplete run directory; inspect before any rerun")
            else:
                stages.append(("train", command))
            evaluate = [sys.executable, str(code / campaign.get("evaluator", "surface_eval_scale.py")), "--campaign", str(args.campaign),
                        "--cell", cell["id"], "--delete-weights",
                        "--steps", ",".join(map(str, cell.get("worker_eval_steps", cell["eval_steps"])))]
            if campaign["phase"] == "SMOKE":
                evaluate += ["--limit-rows", "8"]
            stages.append(("evaluate", evaluate))
            for name, cmd in stages:
                state["active_stage"] = name
                save(status_path, state)
                start = time.time()
                log = state_dir / f"{name}.attempt{attempt}.log"
                with log.open("x") as stream:
                    proc = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, cwd=code)
                    state["child_pid"] = proc.pid
                    save(status_path, state)
                    rc = proc.wait()
                state["stages"].append({"stage": name, "returncode": rc, "seconds": time.time() - start,
                                        "log": str(log), "log_sha256": sha(log)})
                if rc:
                    raise RuntimeError(f"{name} failed; inspect {log}")
            state.update(status="complete", active_stage=None, finished=time.time())
            save(status_path, state)
        except BaseException as exc:
            state.update(status="failed", error=f"{type(exc).__name__}: {exc}", failed=time.time())
            save(status_path, state)
            raise


if __name__ == "__main__":
    main()
