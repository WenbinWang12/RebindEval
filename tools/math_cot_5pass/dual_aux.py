"""Prepare the frozen dual-query experiment and run it on allocated H100s."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys


HERE = Path(__file__).resolve().parent
INPUTS = HERE / "dual_inputs"
PROTOCOL = "77775226d1e8d797be7e83b23de418a31c25076adde28f93b0b57f379bd9af8f"
OPTIM = "e4f_code/vartrace/reuse/optim.py"


def check(ok, message):
    if not ok:
        raise ValueError(str(message))


def install(path, data, sha=None):
    if sha is not None:
        check(hashlib.sha256(data).hexdigest() == sha, f"Unexpected input for {path}")
    if path.exists():
        check(path.read_bytes() == data, f"Different file already exists at {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def stage(root, data_dir):
    import mathdata

    # Recover the byte representation used when the OSU protocol was frozen.
    # Git stores LF, both JSON files had CRLF and only the last line of optim.py had CRLF.
    def original_json(name):
        return (INPUTS / name).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")

    raw = original_json("protocol.json")
    install(root / "protocol.json", raw, PROTOCOL)
    proto = json.loads(raw)
    for rel, sha in proto["code"].items():
        content = (HERE.parent / rel).read_bytes()
        if rel == OPTIM and content.endswith(b"\n") and not content.endswith(b"\r\n"):
            content = content[:-1] + b"\r\n"
        install(root / "tools" / rel, content, sha)
    src = root / "tools" / HERE.name
    for helper in [*HERE.glob("test_dual_*.py"), HERE / "test_aux_queue.py",
                   HERE / "test_aux_launch.py", HERE / "dual_aux.py"]:
        install(src / helper.name, helper.read_bytes())
    for name, sha in proto["data"].items():
        path = root / "data" / name
        if name == "candidate_manifest.json":
            install(path, original_json(name), sha)
        elif name == "candidate_dual.zip":
            install(path, (INPUTS / name).read_bytes(), sha)
        elif data_dir:
            install(path, mathdata.verified(data_dir / name), sha)
        else:
            mathdata.verified(path, download=True)
    return src


def base_model(root, model):
    import transfer_replay as replay

    if model is None:
        model = root / "models" / "SmolLM3-3B-Base"
        if not (model / "REVISION").exists():
            from huggingface_hub import snapshot_download
            snapshot_download(replay.REPO, revision=replay.REVISION, local_dir=model,
                              allow_patterns=list(replay.BASE))
            install(model / "REVISION", replay.REVISION.encode())
    check((model / "REVISION").read_text().strip() == replay.REVISION, "Wrong base model")
    check(not (model / "adapter_config.json").exists(), "Expected the unmodified base model")
    for name, expected in replay.BASE.items():
        check(replay._digest(model / name, git_blob=len(expected) == 40) == expected, model / name)
    return model.resolve()


def prepare(root, model, data_dir):
    check(not (root / "runs").exists() or not any((root / "runs").iterdir()),
          "This run has started. Resume it with run or worker.")
    src = stage(root, data_dir)
    model = base_model(root, model)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", DUAL_TEST_MODEL=str(model))
    for args in (["-m", "unittest", "discover", "-s", str(src), "-p", "test_*.py", "-v"],
                 [str(src / "dual_worker.py"), str(root), "--model", str(model), "--preflight"]):
        subprocess.run([sys.executable, "-B", *args], env=env, check=True, cwd=root)
    receipt = dict(model=str(model), protocol=PROTOCOL,
                   launcher=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    install(root / "prepared.json", (json.dumps(receipt, indent=2) + "\n").encode())
    print("PREPARED", root, PROTOCOL, flush=True)


def frozen(root):
    receipt = json.loads((root / "prepared.json").read_bytes())
    check(receipt["launcher"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "Launcher changed")
    check(receipt["protocol"] == PROTOCOL == hashlib.sha256((root / "protocol.json").read_bytes()).hexdigest(),
          "Changed protocol")
    for rel, sha in json.loads((root / "protocol.json").read_bytes())["code"].items():
        check(hashlib.sha256((root / "tools" / rel).read_bytes()).hexdigest() == sha, rel)
    sys.path.insert(0, str(root / "tools" / HERE.name))
    import dual_worker as queue
    check(queue.dp.HERE == root / "tools" / HERE.name, "Expected the prepared training code")
    return queue, Path(receipt["model"])


def devices(cuda, count, mask):
    check(count > 0 and cuda.device_count() == count, f"Expected {count} visible GPUs")
    names = [cuda.get_device_name(i) for i in range(count)]
    check(len(set(names)) == 1 and "H100" in names[0], f"Expected identical H100s, got {names}")
    tokens = [s.strip() for s in mask.split(",")] if mask is not None else list(map(str, range(count)))
    check(len(tokens) == len(set(tokens)) == count and all(tokens), "Ambiguous GPU allocation")
    return tokens


def launch(root, tokens):
    def start(token):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=token)
        cmd = [sys.executable, "-Bu", str(Path(__file__).resolve()), "worker", str(root)]
        try:
            code = subprocess.run(cmd, env=env).returncode
        except OSError:
            (root / "PAUSE").touch()
            raise
        if code:
            (root / "PAUSE").touch()
        return code

    with ThreadPoolExecutor(max_workers=len(tokens)) as pool:
        codes = list(pool.map(start, tokens))
    check(not any(codes), f"Worker exit codes {codes}. Inspect the job log and runs/*/run.log")


def allocated(args, queue, token):
    import worker
    args.idle_gpu = None
    args.microbatch = queue.dp.MICRO
    args.eval_batch_size = queue.dp.EVAL_BATCH
    print("Allocated H100", socket.gethostname(), token, os.getpid(), flush=True)

    def claim(root, kind, gpu):
        check(shutil.disk_usage(root).free >= 8 * 2**30, "Less than 8 GiB free. Resume after freeing space.")
        return queue.advance(root, kind, gpu)

    worker.watch(args, claim=claim, script="dual_train.py", all_claimed=lambda _: False)


def verify_done(root, queue):
    done = queue.dp.read(root / "DONE.json")
    check(done["formal"] == 60 and done["summary"] == queue.dp.digest(root / "results.json")
          and (root / "results.md").stat().st_size > 0, "Invalid completion receipt")
    stage, pending, selected = queue.dp.next_stage(root)
    check(stage == "report" and not pending and selected == queue.dp.read(root / "selected.json"),
          "Incomplete formal runs or inconsistent rates")
    print("VERIFIED", root, "60 formal runs", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("prepare", "run", "worker", "status", "verify"):
        cmd = sub.add_parser(name)
        cmd.add_argument("root", type=Path)
        if name == "prepare":
            cmd.add_argument("--model", type=Path)
            cmd.add_argument("--data-dir", type=Path)
        if name == "run":
            cmd.add_argument("--gpus", type=int, default=8)
    args = p.parse_args()
    root = args.root = args.root.resolve()
    if args.action == "prepare":
        return prepare(root, args.model, args.data_dir)
    queue, args.model = frozen(root)
    if args.action == "status":
        return queue.status(root)
    if args.action == "verify" or (root / "DONE.json").exists():
        return verify_done(root, queue)
    check(socket.gethostname().split(".")[0] not in queue.CARDS, "Use the OSU queue on OSU hosts")
    check(not any((root / name).exists() for name in ("PAUSE", "STOP")), "Queue paused or stopped")
    queue.init(root, args.model)
    import torch
    tokens = devices(torch.cuda, getattr(args, "gpus", 1), os.environ.get("CUDA_VISIBLE_DEVICES"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.action == "run":
        check(not (root / "reporting.json").exists() and
              all((d / "COMPLETE.json").exists() for d in (root / "runs").iterdir() if d.is_dir()),
              "Check live workers and incomplete claims before (re)launching")
        base_model(root, args.model)
        launch(root, tokens)
    else:
        allocated(args, queue, tokens[0])
    if (root / "STOP").exists() and not (root / "DONE.json").exists():
        print("Stopped before completion", root, flush=True)
        return
    verify_done(root, queue)


if __name__ == "__main__":
    main()
