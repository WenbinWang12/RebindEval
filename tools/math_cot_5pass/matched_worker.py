"""Queue the five paired GSM8K replays in a fresh run directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if __package__:
    from . import worker as w
    from .matched_plan import ANCHORS, ARMS, MICRO, RATES, REVISION, SEED, TARGETS, source_hashes
else:
    import worker as w
    from matched_plan import ANCHORS, ARMS, MICRO, RATES, REVISION, SEED, TARGETS, source_hashes


JOBS = [dict(name=f"matched_{g}_{arm}", mode="matched", optimizer=arm, seed=SEED + i,
             first=g, lr=RATES[arm], smoke=False)
        for i, g in enumerate("ABCDE") for arm in ARMS]


def init(root):
    (root / "runs").mkdir(exist_ok=True, parents=True)
    (root / "logs").mkdir(exist_ok=True)
    data = {name: hashlib.sha256((root / "data" / name).read_bytes()).hexdigest()
            for name in ("train.jsonl", "test.jsonl")}
    protocol = dict(code=source_hashes(), data=data, jobs=JOBS, revision=REVISION, microbatch=MICRO,
                    selection=w.SELECTION, learning_rates=RATES, targets=list(TARGETS),
                    fit="first downward crossing at 10-step probes, interpolate in log NLL",
                    adamw_steps=list(ANCHORS), flops="model + optimizer, cap and linear interpolation")
    with w.locked(root / ".coord.lock"):
        path = root / "protocol.json"
        if not path.exists():
            if any((root / "runs").iterdir()):
                raise FileExistsError("Start the matched replay in a separate run directory")
            w.write(path, protocol)
        elif w.read(path) != protocol:
            raise ValueError("Protocol, data or source changed. Use a separate output directory.")


def all_claimed(root):
    return all((root / "runs" / job["name"]).is_dir() for job in JOBS)


def advance(root, kind=None, gpu=None):
    with w.locked(root / ".coord.lock"):
        if w.done(root) or (root / "PAUSE").exists():
            return None
        todo = w.missing(root, JOBS)
        if not todo:
            try:
                with (root / "logs" / "audit.log").open("a") as log:
                    subprocess.run([sys.executable, str(w.HERE / "matched_report.py"), str(root)],
                                   check=True, stdout=log, stderr=subprocess.STDOUT)
                report = w.read(root / "report.json")
                if (report["learning_rates"] != RATES or report["pairs"] != 5
                        or any(row["n_pairs"] != 5 for row in report["equal_flops"])):
                    raise ValueError("Incomplete matched report")
                w.write(root / "DONE.json", dict(time=time.time(), rates=RATES, pairs=5))
            except Exception:
                (root / "PAUSE").touch()
                raise
            return None
        if kind is None:
            return None
        for job in todo:
            folder = root / "runs" / job["name"]
            if folder.exists():
                continue
            binding = root / ("gpu_type_" + job["first"] + ".json")
            if binding.exists() and w.read(binding)["type"] != kind:
                continue
            if not binding.exists():
                w.write(binding, dict(type=kind))
            folder.mkdir()
            w.write(folder / "claim.json", dict(job=job, time=time.time(), host=w.HOST,
                                                pid=os.getpid(), gpu=gpu, gpu_type=kind))
            return job
    return None


def status(root):
    jobs = {}
    for job in JOBS:
        folder = root / "runs" / job["name"]
        if not folder.exists():
            jobs[job["name"]] = "waiting"
            continue
        progress = folder / "metrics.jsonl"
        state = next((k for k in ("FAILED", "COMPLETE") if (folder / (k + ".json")).exists()),
                     "claimed")
        jobs[job["name"]] = dict(state=state, steps=len(progress.read_bytes().splitlines())
                                 if progress.exists() else 0, tests=len(list(folder.glob("main_*_test.json"))))
    print(json.dumps(dict(done=(root / "DONE.json").exists(), paused=(root / "PAUSE").exists(),
                          stopped=(root / "STOP").exists(), jobs=jobs), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--idle-gpu", type=int)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    args.root = args.root.resolve()
    if args.status:
        return status(args.root)
    if not args.model or (args.model / "REVISION").read_text().strip() != REVISION:
        parser.error("Supply --model for the frozen SmolLM3-3B-Base revision")
    args.model = args.model.resolve()
    args.microbatch, args.eval_batch_size = MICRO, 64
    for k, v in dict(OMP_NUM_THREADS="4", RAYON_NUM_THREADS="4", HF_HUB_OFFLINE="1",
                     PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True").items():
        os.environ.setdefault(k, v)
    init(args.root)
    advance(args.root)
    w.watch(args, claim=advance, script="matched_train.py", all_claimed=all_claimed)


if __name__ == "__main__":
    main()
