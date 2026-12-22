"""Evaluate published VarTrace passes 2, 4 and 8 after the 41-state transfer study.

Run from the same source tree as transfer.py. RUN is the completed default study.
EXT is a separate output directory. Allow about 175 GB of additional disk space.

    python transfer_extend.py plan
    # Optional CPU prefetch while the prepared parent is still running.
    python transfer_extend.py prefetch "$EXT" --parent "$RUN" --workers 4
    # Wait for parent completion and prefetch exit before prepare.
    python transfer_extend.py prepare "$EXT" --parent "$RUN" --workers 4
    python transfer_extend.py run "$EXT" --gpus 8
    python transfer_extend.py status "$EXT"

For multiple nodes, replace run with one worker "$EXT" per allocated GPU on a
shared filesystem with flock, then use report "$EXT" once all workers exit.
Touch EXT/STOP to stop new claims. Resume in place with the same source files.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

if __package__:
    from . import transfer as t
else:
    import transfer as t


SCRIPT = Path(__file__).resolve()
PASSES = (2, 4, 8)


def design(batch=16):
    """Construct the set difference and leave all bases out of the dispatch list."""
    old = t.design(batch=batch)
    full = t.design((1, *PASSES), batch)
    jobs = {k: j for k, j in full["jobs"].items() if k not in old["jobs"]}
    groups = {k: [name for name in names if name in jobs]
              for k, names in full["groups"].items() if k not in old["groups"]}
    if (len(jobs) != 48 or len(groups) != 12 or any(len(g) != 4 for g in groups.values())
            or set(jobs) != {name for group in groups.values() for name in group}):
        raise ValueError("Expected 48 new checkpoints in 12 matched groups")
    weights = {job["source"]["sha256"]["model.safetensors"]
               for job in old["jobs"].values() if job["kind"] == "published"}
    for job in jobs.values():
        src = job["source"]
        base = old["jobs"][f"base_{src['size']}_{src['pretrain']}"]["source"]
        digest = src["sha256"]["model.safetensors"]
        if (job["kind"] != "published" or job["arm"] not in t.ARMS
                or src["task"] != "vartrace" or src["passes"] not in PASSES
                or src["optimizer"] != job["arm"] or src["pretrain"] not in t.ARMS
                or digest in weights or any(src["sha256"][k] != base["sha256"][k]
                    for k in ("config.json", "tokenizer.json", "tokenizer_config.json",
                              "special_tokens_map.json"))
                or src["step"] != 682 * src["passes"]):
            raise ValueError(f"Unexpected source for {job['name']}")
        weights.add(digest)
    plan = dict(full, jobs=jobs, groups=groups, vt_passes=list(PASSES))
    plan["code"][f"math_cot_5pass/{SCRIPT.name}"] = t.ev.sha(SCRIPT)
    for names in groups.values():
        t.report.design(t.cohort(plan, names))
    return plan


def describe(plan):
    print(json.dumps(dict(groups=list(plan["groups"]), checkpoints=len(plan["jobs"]),
                          samples=len(plan["jobs"]) * plan["questions"] * plan["n"],
                          published_weight_GB=round(sum(j["source"]["model_bytes"]
                              for j in plan["jobs"].values()) / 1e9, 2),
                          replays=0, n=plan["n"], ks=plan["ks"],
                          batch_questions=plan["batch_questions"]), indent=2))


def check_receipt(root, job, plan, proto):
    """Use strict metadata checks before passing any records to the original scorer."""
    out = root / "runs" / job["name"]
    done = t.read(out / "COMPLETE.json")
    cfg = t.read(out / "config.json")
    expected = {k: job[k] for k in ("name", "block", "arm")}
    expected.update(n=plan["n"], questions=plan["questions"],
                    count=plan["questions"] * plan["n"])
    if (any(type(done.get(k)) is not type(v) or done[k] != v for k, v in expected.items())
            or (out / "FAILED.json").exists() or cfg["job"] != job
            or cfg["protocol_sha256"] != proto or cfg["dtype"] != "bf16"
            or done["config_sha256"] != t.ev.sha(out / "config.json")
            or done["samples_sha256"] != t.ev.sha(out / "samples.jsonl")
            or (job["kind"] == "published"
                and cfg["weights_sha256"] != job["source"]["sha256"]["model.safetensors"])):
        raise ValueError(f"Invalid transfer result in {out}")
    return {k: cfg[k] for k in ("gpu", "torch", "transformers", "dtype")}


def link_parent(root, parent, *, audit):
    """Pin the parent protocol and all 41 receipts. No write path leads into RUN."""
    root, parent = root.resolve(), parent.resolve()
    if root.is_relative_to(parent) or parent.is_relative_to(root):
        raise ValueError("Use disjoint directories for the original and extended runs")
    old = t.frozen(parent)
    proto = t.ev.sha(parent / "protocol.json")
    done = t.read(parent / "DONE.json")
    if (old["vt_passes"] != [1] or len(old["jobs"]) != 41
            or done["protocol_sha256"] != proto or done["checkpoints"] != 41
            or done["samples"] != 41 * old["questions"] * old["n"]
            or done["groups"] != list(old["groups"])):
        raise ValueError("Expected a completed 41-checkpoint default study")
    digest = hashlib.sha256()
    for name, job in old["jobs"].items():
        digest.update((parent / "runs" / name / "COMPLETE.json").read_bytes())
        if audit:
            check_receipt(parent, job, old, proto)
    plan = design(old["batch_questions"])
    plan["parent"] = dict(path=str(parent), protocol_sha256=proto,
                          receipts_sha256=digest.hexdigest())
    return plan, old


def downloads(root, plan, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        checks = {name: pool.submit(t.check_source, root, job, True)
                  for name, job in plan["jobs"].items()}
        for name, check in checks.items():
            check.result()
            print("Verified", name, flush=True)


def prefetch_manifest(parent, plan):
    return dict(parent=str(parent.resolve()), protocol_sha256=t.ev.sha(parent / "protocol.json"),
                code=plan["code"], jobs=list(plan["jobs"]))


def prefetch(root, parent, workers):
    """Download only the additional files. No access to unfinished model outputs."""
    root, parent = root.resolve(), parent.resolve()
    if root.is_relative_to(parent) or parent.is_relative_to(root):
        raise ValueError("Use disjoint directories")
    old = t.frozen(parent)
    if old["vt_passes"] != [1] or len(old["jobs"]) != 41:
        raise ValueError("Expected a prepared default study")
    plan = design(old["batch_questions"])
    marker = prefetch_manifest(parent, plan)
    root.mkdir(parents=True, exist_ok=True)
    if not any(root.iterdir()):
        t.ev.save(root / "PREFETCH.json", marker)
    if (any(p.name not in {"PREFETCH.json", "sources"} or p.is_symlink() for p in root.iterdir())
            or t.read(root / "PREFETCH.json") != marker):
        raise ValueError("Unexpected prefetch directory. Use prepare after the parent completes.")
    downloads(root, plan, workers)


def prepare(root, parent, workers):
    plan, _ = link_parent(root, parent, audit=True)
    root.mkdir(parents=True, exist_ok=True)
    cfg = root / "protocol.json"
    if cfg.exists():
        if t.read(cfg) != plan:
            raise ValueError("Different protocol or parent. Use a new extension directory.")
    else:
        if any(root.iterdir()) and (
                any(p.name not in {"PREFETCH.json", "sources"} or p.is_symlink() for p in root.iterdir())
                or t.read(root / "PREFETCH.json") != prefetch_manifest(parent, plan)):
            raise ValueError("Expected an empty or pre-fetched extension directory")
        t.ev.save(cfg, plan)
    for sub in ("runs", "logs", "data", "reports"):
        (root / sub).mkdir(exist_ok=True)
    t.ev.questions(parent)
    test = root / "data" / "test.jsonl"
    if not test.exists():
        shutil.copyfile(parent / "data" / test.name, test.with_suffix(".partial"))
        test.with_suffix(".partial").replace(test)
    t.ev.questions(root)
    downloads(root, plan, workers)
    t.ev.save(root / "READY.json", dict(protocol_sha256=t.ev.sha(cfg), time=time.time()))
    describe(plan)


def frozen(root, audit=False):
    path = root / "protocol.json"
    if t.ev.sha(path) != t.read(root / "READY.json")["protocol_sha256"]:
        raise ValueError("Run prepare before using this directory")
    plan = t.read(path)
    expected, old = link_parent(root, Path(plan["parent"]["path"]), audit=audit)
    if expected != plan:
        raise ValueError("Protocol, source code or original run changed")
    return plan, old


def worker(root, plan):
    import fcntl
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Allocate one visible device per worker")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    for name in plan["jobs"]:
        if (root / "STOP").exists():
            return
        with (root / "logs" / f"{name}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (root / "runs" / name / "COMPLETE.json").exists():
                continue
            cmd = [sys.executable, "-u", str(SCRIPT), "_one", str(root), name]
            print(time.ctime(), "Starting", name, flush=True)
            with (root / "logs" / f"{name}.log").open("a") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                               env=env, pass_fds=(lock.fileno(),))
            print(time.ctime(), "Finished", name, flush=True)


def launch(root, gpus):
    import torch
    if gpus < 1 or torch.cuda.device_count() != gpus:
        raise ValueError(f"Expected exactly {gpus} allocated GPUs")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = ([x.strip() for x in mask.split(",")] if mask is not None
               else [str(i) for i in range(gpus)])
    if len(devices) != gpus or len(set(devices)) != gpus or "" in devices:
        raise ValueError("Invalid GPU mask")

    def start(device):
        cmd = [sys.executable, "-u", str(SCRIPT), "worker", str(root)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
        return subprocess.run(cmd, env=env).returncode

    with ThreadPoolExecutor(max_workers=gpus) as pool:
        codes = list(pool.map(start, devices))
    if any(codes):
        raise RuntimeError(f"Worker exit codes {codes}. Inspect {root / 'logs'} before resuming.")
    if not (root / "STOP").exists():
        aggregate(root)


def verify_answers(folder, rows):
    """Re-score raw text against the pinned questions before combining campaigns."""
    with (folder / "samples.jsonl").open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            row = json.loads(line)
            q = row["id"]
            if (type(q) is not int or not 0 <= q < len(rows) or rows[q]["gold"] != row["gold"]
                    or any(row[k] != v for k, v in t.ev.answers(row["text"]).items())):
                raise ValueError(f"Wrong reference or parsed answer at {folder}, line {i}")


def aggregate(root):
    plan, old = frozen(root, audit=True)
    parent = Path(plan["parent"]["path"])
    proto = t.ev.sha(root / "protocol.json")
    questions = t.ev.questions(root)
    if t.ev.questions(parent) != questions or len(questions) != plan["questions"]:
        raise ValueError("Different GSM8K questions")
    env = {name: check_receipt(root, job, plan, proto) for name, job in plan["jobs"].items()}
    for name in old["jobs"]:
        if name.startswith(("vartrace_", "base_")):
            cfg = t.read(parent / "runs" / name / "config.json")
            env[name] = {k: cfg[k] for k in ("gpu", "torch", "transformers", "dtype")}
    for name in env:
        verify_answers((parent if name in old["jobs"] else root) / "runs" / name, questions)
    groups = {}
    lines = ["# VarTrace transfer to GSM8K by training pass", "",
             "The base and pass 1 rows use the original campaign's samples. Only passes 2, 4 "
             "and 8 were newly evaluated. Each model has eight draws per question. "
             "Intervals resample questions within a pretraining source. Changes across passes "
             "are descriptive.", "", f"Original protocol SHA-256 `{plan['parent']['protocol_sha256']}`.",
             "", "| Study | Source | k | Base (%) | AdamW (%) | Muon (%) | Muon − AdamW (pp) [95% CI] |",
             "|:--|:--|--:|--:|--:|--:|--:|"]
    if len({tuple(e.values()) for e in env.values()}) > 1:
        lines[2:2] = ["**Check the mixed execution environments in report.json.**", ""]
    for size in t.SIZES:
        ref = f"vartrace_{size}_p1"
        one = t.report.summarize(parent, t.cohort(old, old["groups"][ref]))
        for p in (1, *PASSES):
            key = f"vartrace_{size}_p{p}"
            if p == 1:
                result = one
            else:
                result = t.report.summarize(root, t.cohort(plan, plan["groups"][key]))
                for block, entry in result["by_block"].items():
                    base = one["by_block"][block]["models"]["base"]
                    entry["models"]["base"] = base
                    result["models"][base] = one["models"][base]
            result["from_parent"] = [k for k in result["models"] if k in old["jobs"]]
            groups[key] = result
            t.ev.save(root / "reports" / f"{key}.json", result)
            (root / "reports" / f"{key}.md").write_text(t.report.markdown(result), encoding="utf-8")
            for block, entry in result["by_block"].items():
                for k in map(str, plan["ks"]):
                    scores = [result["models"][entry["models"][a]]["pass_pct"]["prediction"][k]
                              for a in ("base", *t.ARMS)]
                    gap = entry["paired"]["prediction"][k]
                    lo, hi = gap["ci95_pp"]
                    lines.append(f"| [{key}](reports/{key}.md) | {block} | {k} | {scores[0]:.2f} | "
                                 f"{scores[1]:.2f} | {scores[2]:.2f} | {gap['muon_minus_adamw_pp']:+.2f} "
                                 f"[{lo:+.2f}, {hi:+.2f}] |")
    t.ev.save(root / "report.json", dict(protocol_sha256=proto, parent=plan["parent"],
                                         environments=env, groups=groups))
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    t.ev.save(root / "DONE.json", dict(protocol_sha256=proto, checkpoints=len(plan["jobs"]),
                                       samples=len(plan["jobs"]) * plan["n"] * plan["questions"],
                                       groups=list(plan["groups"]), reference_groups=4, time=time.time()))
    print(root / "report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("plan", "prefetch", "prepare", "run", "worker", "_one", "report", "status"):
        p = sub.add_parser(cmd)
        if cmd != "plan":
            p.add_argument("root", type=Path)
        if cmd in ("prefetch", "prepare"):
            p.add_argument("--parent", type=Path, required=True)
            p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
        if cmd == "_one":
            p.add_argument("name")
        if cmd == "run":
            p.add_argument("--gpus", type=int, default=8)
    args = parser.parse_args()
    for k, v in dict(OMP_NUM_THREADS="4", RAYON_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
                     PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True").items():
        os.environ.setdefault(k, v)
    if args.command == "plan":
        return describe(design())
    root = args.root.resolve()
    if args.command == "prefetch":
        return prefetch(root, args.parent.resolve(), args.workers)
    if args.command == "prepare":
        return prepare(root, args.parent.resolve(), args.workers)
    if args.command == "report":
        return aggregate(root)
    plan, _ = frozen(root)
    if args.command == "worker":
        worker(root, plan)
    elif args.command == "run":
        launch(root, args.gpus)
    elif args.command == "_one":
        job = plan["jobs"][args.name]
        t.check_source(root, job)
        t.ev.evaluate(root, job, plan, t.local_source(root, job))
    else:
        count = 0
        for name in plan["jobs"]:
            folder = root / "runs" / name
            done = (folder / "COMPLETE.json").exists()
            count += int(done)
            parts = len(list((folder / "chunks").glob("*.jsonl")))
            print(name, "complete" if done else f"{parts} batches")
        print(f"{count}/48 new checkpoints, audited={(root / 'DONE.json').exists()}")


if __name__ == "__main__":
    main()
