"""Direct GSM8K transfer from VarTrace and iGSM, one checkpoint per GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if __package__:
    from . import mathdata, transfer_eval as ev, transfer_replay as replay, transfer_report as report
else:
    import mathdata
    import transfer_eval as ev
    import transfer_replay as replay
    import transfer_report as report


HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "transfer_sources.json"
SIZES = ("1.2b", "520m", "300m", "130m")
ARMS = ("adamw", "muon")
PASSES = (1, 2, 4, 8)


def read(path):
    return json.loads(path.read_bytes())


def sources():
    src = read(MANIFEST)
    if src["version"] != 1 or len(src["bases"]) != 8 or len(src["sources"]) != 76:
        raise ValueError("Unexpected checkpoint inventory")
    return src


def code_hashes():
    paths = [HERE / f for f in ("transfer.py", "transfer_eval.py", "transfer_report.py",
                                "transfer_replay.py", "mathdata.py", MANIFEST.name)]
    paths += [replay.SRC / f for f in ("train.py", "data.py", "probes.py", "selection_probes.py",
                                       "sources.py", "prepare.py")]
    paths += [replay.VT / f for f in ("vt_generate.py", "vt_task.py", "vt_audit.py",
                                      "surface_contract.py", "reuse/optim.py")]
    paths.append(HERE.parent / "analysis" / "vt_rescore.py")
    return {p.relative_to(HERE.parent).as_posix(): ev.sha(p) for p in paths}


def design(passes=(1,), batch=16):
    src = sources()
    if (not passes or passes[0] != 1 or tuple(sorted(set(passes))) != tuple(passes)
            or not set(passes).issubset(PASSES) or not 1 <= batch <= 32):
        raise ValueError("Choose a sorted list of passes beginning at 1, and 1–32 questions per batch")
    jobs, groups = {}, {}

    def add(group, name, block, arm, kind, **info):
        item = dict(name=name, arm=arm, block=block, kind=kind, **info)
        if jobs.setdefault(name, item) != item:
            raise ValueError(f"Conflicting jobs for {name}")
        groups.setdefault(group, []).append(name)

    # Dispatch the four replays first. Their training and evaluation run on the same device.
    group = "smol3b_vartrace_p1"
    for block in replay.BLOCKS:
        for arm in ARMS:
            add(group, f"smol3b_{block}_{arm}", block, arm, "replay", lr=replay.RATES[arm],
                step=682, revision=replay.REVISION)
    add(group, "smol3b_base", "base", "base", "smol3b_base", revision=replay.REVISION)

    bases = {(b["size"], b["pretrain"]): b for b in src["bases"]}
    direct = {(s["size"], s["pretrain"], s["task"], s["passes"], s["optimizer"]): s
              for s in src["sources"]}
    for p in passes:
        for size in SIZES:
            for task in ("vartrace", "igsm"):
                if task == "igsm" and (p != 1 or size == "130m"):
                    continue
                group = f"{task}_{size}_p{p}"
                for pre in ARMS:
                    block = "pretrain_" + pre
                    base = bases[size, pre]
                    for arm in ARMS:
                        spec = direct[size, pre, task, p, arm]
                        if (spec["base_repo"] != base["repo"] or spec["base_revision"] != base["revision"]
                                or spec["step"] != p * 682
                                or spec["sha256"]["tokenizer.json"] != base["sha256"]["tokenizer.json"]):
                            raise ValueError(f"Wrong source for {group}, {block}, {arm}")
                        add(group, f"{group}_{pre}_{arm}", block, arm, "published", source=spec)
                    add(group, f"base_{size}_{pre}", block, "base", "published", source=base)
    plan = dict(jobs=jobs, groups=groups, code=code_hashes(), vt_passes=list(passes),
                n=8, ks=[1, 2, 4, 8], questions=1319, batch_questions=batch,
                prompt=ev.PROMPT, generation=ev.SETTINGS, seed=ev.SEED,
                test_sha256=mathdata.HASHES["test.jsonl"])
    for names in groups.values():
        report.design(cohort(plan, names))
    return plan


def cohort(plan, names):
    return dict(n=plan["n"], ks=plan["ks"], questions=plan["questions"],
                models=[plan["jobs"][k] for k in names])


def describe(plan):
    total = sum(j.get("source", {}).get("model_bytes", 0) for j in plan["jobs"].values())
    print(json.dumps(dict(groups=list(plan["groups"]), checkpoints=len(plan["jobs"]),
                          samples=len(plan["jobs"]) * plan["questions"] * plan["n"],
                          published_weight_GB=round(total / 1e9, 2), smol3b_replays=4,
                          n=plan["n"], ks=plan["ks"], batch_questions=plan["batch_questions"]),
                     indent=2))


def local_source(root, job):
    if job["kind"] != "published":
        return root / "sources" / "smol3b" / "base"
    return root / "sources" / job["name"] / job["source"]["subfolder"]


def check_source(root, job, download=False):
    spec = job["source"]
    folder = local_source(root, job)
    for name, expected in spec["sha256"].items():
        dest = folder / name
        if download and not dest.is_file():
            from huggingface_hub import hf_hub_download
            hf_hub_download(repo_id=spec["repo"], revision=spec["revision"], filename=name,
                            subfolder=spec["subfolder"] or None, token=False,
                            local_dir=root / "sources" / job["name"])
        if ev.sha(dest) != expected:
            raise ValueError(f"Checkpoint file changed: {dest}")
    if (folder / "adapter_config.json").exists():
        raise ValueError(f"Unexpected adapter in {folder}")


def prepare(root, plan, workers):
    root.mkdir(exist_ok=True, parents=True)
    cfg = root / "protocol.json"
    if cfg.exists():
        if read(cfg) != plan:
            raise ValueError("Source or protocol changed. Use a new run directory.")
    elif any(root.iterdir()):
        raise ValueError("Start with an empty output directory")
    else:
        ev.save(cfg, plan)
    for sub in ("runs", "logs", "data", "reports"):
        (root / sub).mkdir(exist_ok=True)
    mathdata.verified(root / "data" / "test.jsonl", download=True)
    ev.questions(root)
    tasks = [j for j in plan["jobs"].values() if j["kind"] == "published"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        base = pool.submit(replay.prepare, root)
        checks = [pool.submit(check_source, root, j, True) for j in tasks]
        base.result()
        for job, check in zip(tasks, checks, strict=True):
            check.result()
            print("Verified", job["name"], flush=True)
    ev.save(root / "READY.json", dict(protocol_sha256=ev.sha(cfg), time=time.time()))
    describe(plan)


def frozen(root):
    cfg = root / "protocol.json"
    if ev.sha(cfg) != read(root / "READY.json")["protocol_sha256"]:
        raise ValueError("Run prepare before launching workers")
    plan = read(cfg)
    if plan != design(plan["vt_passes"], plan["batch_questions"]):
        raise ValueError("Checkout and protocol differ")
    return plan


def run_one(root, job, plan):
    source = local_source(root, job)
    weights = None
    if job["kind"] == "published":
        check_source(root, job)
    elif job["kind"] == "replay":
        weights = replay.replay(root, job["block"], job["arm"])
    else:
        replay.verify_inputs(root)
    ev.evaluate(root, job, plan, source, weights)


def worker(root, plan):
    """Each child inherits exactly one visible GPU. The lock also covers a restarted worker."""
    import fcntl
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each worker requires one allocated device")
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
            print(time.ctime(), "Starting", name, flush=True)
            with (root / "logs" / f"{name}.log").open("a") as stream:
                cmd = [sys.executable, "-u", str(HERE / "transfer.py"), "_one", str(root), name]
                subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT,
                               env=env, pass_fds=(lock.fileno(),))
            print(time.ctime(), "Finished", name, flush=True)


def launch(root, plan, gpus):
    import torch
    count = torch.cuda.device_count()
    if gpus < 1 or gpus != count:
        raise ValueError(f"Expected exactly {gpus} visible devices, got {count}. Check the allocation.")
    # Split only the mask given to this allocation. With no mask each child uses
    # the parent's CUDA_DEVICE_ORDER and its own CUDA ordinal.
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = ([s.strip() for s in mask.split(",")] if mask is not None
               else [str(i) for i in range(count)])
    if len(devices) != count or len(set(devices)) != count or "" in devices:
        raise RuntimeError("Expected a unique device mask for every allocated GPU")

    def start(device):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
        cmd = [sys.executable, "-u", str(HERE / "transfer.py"), "worker", str(root)]
        return subprocess.run(cmd, env=env).returncode
    with ThreadPoolExecutor(max_workers=count) as pool:
        codes = list(pool.map(start, devices))
    if any(codes):
        raise RuntimeError(f"Worker exit codes {codes}. Check {root / 'logs'} before resuming.")
    if not (root / "STOP").exists():
        aggregate(root, plan)


def aggregate(root, plan):
    groups = {}
    proto = ev.sha(root / "protocol.json")
    for name, job in plan["jobs"].items():
        folder = root / "runs" / name
        if not (folder / "COMPLETE.json").is_file():
            raise RuntimeError(f"Missing {name}. Resume the run before reporting.")
        receipt, cfg = read(folder / "COMPLETE.json"), read(folder / "config.json")
        if (receipt["name"] != name or receipt["count"] != plan["n"] * plan["questions"]
                or receipt["config_sha256"] != ev.sha(folder / "config.json")
                or receipt["samples_sha256"] != ev.sha(folder / "samples.jsonl")
                or cfg["job"] != job or cfg["protocol_sha256"] != proto):
            raise ValueError(f"Unverified result for {name}")
    lines = ["# Direct GSM8K transfer", "",
             "No GSM8K training examples or demonstrations enter this evaluation. "
             "Each cell averages 1,319 test questions, with eight samples per question. "
             "Differences are Muon minus AdamW in percentage points. "
             "The SmolLM3 weights are VarTrace replays. The other weights are released checkpoints.",
             "", "Each linked table includes paired intervals and alternative answer parsers.", "",
             "| Study | Block or source | k | Base (%) | AdamW (%) | Muon (%) | Difference (pp) [95% CI] |",
             "|:--|:--|--:|--:|--:|--:|--:|"]
    for key, names in plan["groups"].items():
        result = report.summarize(root, cohort(plan, names))
        groups[key] = result
        ev.save(root / "reports" / (key + ".json"), result)
        (root / "reports" / (key + ".md")).write_text(report.markdown(result), encoding="utf-8")
        for block, b in result["by_block"].items():
            for k in map(str, plan["ks"]):
                names = b["models"]
                vals = [result["models"][names.get(arm, "smol3b_base")]["pass_pct"]["prediction"][k]
                        for arm in ("base", *ARMS)]
                d = b["paired"]["prediction"][k]
                lo, hi = d["ci95_pp"]
                lines.append(f"| [{key}](reports/{key}.md) | {block} | {k} | {vals[0]:.2f} | "
                             f"{vals[1]:.2f} | {vals[2]:.2f} | {d['muon_minus_adamw_pp']:+.2f} "
                             f"[{lo:+.2f}, {hi:+.2f}] |")
    ev.save(root / "report.json", dict(protocol_sha256=proto, groups=groups))
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ev.save(root / "DONE.json", dict(protocol_sha256=proto, checkpoints=len(plan["jobs"]),
                                    samples=len(plan["jobs"]) * plan["n"] * plan["questions"],
                                    groups=list(groups), time=time.time()))
    print(root / "report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "prepare", "run", "worker", "_one", "report", "status"):
        p = sub.add_parser(command)
        if command != "plan":
            p.add_argument("root", type=Path)
        if command in ("plan", "prepare"):
            p.add_argument("--vt-passes", nargs="+", type=int, choices=PASSES, default=[1])
            p.add_argument("--batch-questions", type=int, default=16)
        if command == "prepare":
            p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
        if command == "_one":
            p.add_argument("name")
        if command == "run":
            p.add_argument("--gpus", type=int, default=8)
    args = parser.parse_args()
    for key, value in dict(OMP_NUM_THREADS="4", RAYON_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
                           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True").items():
        os.environ.setdefault(key, value)
    if args.command == "plan":
        return describe(design(args.vt_passes, args.batch_questions))
    root = args.root.resolve()
    if args.command == "prepare":
        return prepare(root, design(args.vt_passes, args.batch_questions), args.workers)
    if args.command == "status":
        plan = read(root / "protocol.json")
        completed = 0
        for name in plan["jobs"]:
            out = root / "runs" / name
            done = (out / "COMPLETE.json").exists()
            completed += int(done)
            parts = len(list((out / "chunks").glob("*.jsonl")))
            count = min(plan["questions"], parts * plan["batch_questions"])
            print(name, "complete" if done else f"{count}/{plan['questions']} questions")
        print(f"{completed}/{len(plan['jobs'])} checkpoints, audited={(root / 'DONE.json').exists()}")
        return
    plan = frozen(root)
    if args.command == "run":
        launch(root, plan, args.gpus)
    elif args.command == "worker":
        worker(root, plan)
    elif args.command == "_one":
        run_one(root, plan["jobs"][args.name], plan)
    else:
        aggregate(root, plan)


if __name__ == "__main__":
    main()
