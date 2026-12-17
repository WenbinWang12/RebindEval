"""Print one-epoch commands or freeze an equal-fit plan at previously selected rates."""
import argparse
import json
from pathlib import Path
import shlex
import sys

from equalfit.analyze import ARMS, BLOCKS, STEPS, TARGET, validate_plan
from equalfit.run import check, read, sha
from lr_select import rate_name
from sources import MICROBATCH, MODELS, pretraining


HERE = Path(__file__).resolve().parent
VT = HERE.parent / "e4f_code" / "vartrace"
MODULES = {p.name: p for p in (
    *HERE.glob("*.py"), VT / "vt_generate.py", VT / "vt_task.py",
    VT / "reuse" / "optim.py", HERE.parent / "analysis" / "vt_rescore.py",
)}


def selected(models, keys):
    jobs = []
    for key in keys:
        row = models[key]
        repo, revision = MODELS[key]
        if (row["repo"], row["revision"], row["pretrain_optimizer"]) != (repo, revision, pretraining(repo)):
            raise ValueError(f"Unexpected release for {key}")
        for block, (rotation, seed) in BLOCKS.items():
            folder = "grid" if block == "k0" else "replicate"
            for arm in ARMS:
                decision = row["selection"][arm]
                lr = decision["best_lr"]
                if not decision["final"]:
                    raise ValueError(f"Unresolved rate for {key}/{arm}")
                cell = f"{key}_{arm}_{rate_name(lr)}"
                if cell != decision["best_cell"] or cell != row[folder]["selected_cells"][arm]:
                    raise ValueError(f"Inconsistent selected rate for {key}/{block}/{arm}")
                jobs.append(dict(id=f"{key}_{block}_{arm}", model=key, repo=repo,
                                 revision=revision, pretrain_optimizer=pretraining(repo),
                                 block=block, optimizer=arm, lr=lr, rotation=rotation, seed=seed,
                                 microbatch=MICROBATCH[key], offload=key == "qwen7b",
                                 source=f"{folder}/{cell}"))
    validate_plan(jobs)
    return jobs


def command(root, job, save_weights):
    args = [sys.executable, HERE / "train.py", "--model", root / "models" / job["repo"].split("/")[-1],
            "--data-dir", root / "data", "--out-dir", root / job["source"],
            "--optimizer", job["optimizer"], "--lr", job["lr"], "--microbatch", job["microbatch"],
            "--rotation", job["rotation"], "--seed", job["seed"], "--quick-step", 0]
    if job["block"] == "k0":
        args.append("--with-val")
    if job["offload"]:
        args.append("--offload")
    if not save_weights:
        args.append("--no-save-weights")
    return shlex.join(map(str, args))


def freeze(root, scan, jobs):
    from rescore import HASHES

    # Replay the exact files used by the local training runs. Only copy modules
    # from this checkout, even when the training records came from elsewhere.
    dest = root / "equalfit"
    data = root / "data"
    if any(sha(data / f"probe_{p}.jsonl") != digest for p, digest in HASHES.items()):
        raise ValueError("Expected the original VarTrace v1 Train, Seen and Rebind probes")
    plan = dict(target=TARGET, steps=STEPS, primary="valid", jobs=jobs,
                selection_sha256=sha(scan), probes=HASHES)
    modules = {}
    for job in jobs:
        source = root / job["source"]
        cfg = read(source / "config.json")
        if (read(source / "COMPLETE.json")["step"] != 682 or
                len((source / "metrics.jsonl").read_bytes().splitlines()) != 682 or
                cfg["with_val"] != (job["block"] == "k0") or cfg["data"]["events"] != 43648):
            raise ValueError(f"Expected a complete one-epoch run for {job['id']}")
        job.update(code="equalfit/code", original_gpu=cfg["gpu"], code_sha256=cfg["code_sha256"],
                   schedule_sha256=cfg["data"]["schedule_sha256"])
        for name, digest in cfg["code_sha256"].items():
            if name not in MODULES or sha(MODULES[name]) != digest:
                raise ValueError(f"Training source changed for {job['id']}: {name}")
            modules[name] = MODULES[name]
    code = dest / "code"
    code.mkdir(parents=True, exist_ok=True)
    for name, path in modules.items():
        copy = code / name
        if copy.exists():
            if sha(copy) != sha(path):
                raise ValueError(f"Previously frozen code differs in {name}")
        else:
            with copy.open("xb") as out:
                out.write(path.read_bytes())
    for job in jobs:
        check(root, job, data, plan)
    with (dest / "plan.json").open("x", encoding="utf8", newline="\n") as out:
        json.dump(plan, out, indent=2)
        out.write("\n")
    for job in jobs:
        print(job["id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("commands", "plan"))
    parser.add_argument("root", type=Path)
    parser.add_argument("scan", type=Path)
    parser.add_argument("models", nargs="+", choices=MODELS)
    parser.add_argument("--save-weights", action="store_true", help="Write the final state dict for each one-epoch run")
    args = parser.parse_args()
    jobs = selected(read(args.scan)["models"], args.models)
    if args.action == "commands":
        for job in jobs:
            print(command(args.root.resolve(), job, args.save_weights))
    else:
        if args.save_weights:
            parser.error("--save-weights is only for one-epoch commands")
        freeze(args.root.resolve(), args.scan, jobs)
