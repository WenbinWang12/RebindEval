"""Parts A to J on the Muon-pretrained bases at 130M, 300M, 520M and 1.2B.

See FOLLOWUP_20270101_L.md. Nothing here trains by itself. The frozen runners of parts A to J run
unchanged, and this module hands them three things: the base of a width, its microbatch, and the
peak rates that belong to that base. The runners, their plans and their reports keep their own rate
labels, AdamW 1e-4, 2e-4, 3e-4 and Muon 1e-3, 5e-4, 3e-4. A label names the role of a cell. The rate
that a hidden optimizer really takes is set here, inside its step, and logged at every update.

One root holds everything: $MBASE/<size>/<part>. One command runs a whole node:

    python -u -m tools.order_followup.ch_mbase node --sizes 130m 300m 520m --gpus 0 1 2 3 4 5 6 7
"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from . import (ch_bridge, ch_dataswitch, ch_edit, ch_edit_adamw, ch_equal, ch_rates, ch_run as ch, ch_spectral, ch_swap,
               ch_symmetric as sym, probes)

D = ch.D
VERSION = "ch-mbase-v1"
SIZES = ("130m", "300m", "520m", "1.2b")
# The label of each native cell in the frozen code.
NATIVE = {"adamw": 1e-4, "muon": 1e-3}
# Real peak rates behind the labels of every part but J. The native rates are those of the main table for
# these bases. The others sit around the rate at which one optimizer is expected to move as far as the
# other does at its native rate: 0.8 and 1.4 times it for AdamW, 1.15 and 0.55 times it for Muon's family.
RATES = {
    "130m": {"adamw": {1e-4: 3e-5, 2e-4: 6.4e-5, 3e-4: 1.1e-4}, "muon": {1e-3: 3e-4, 5e-4: 1.4e-4, 3e-4: 6.5e-5}},
    "300m": {"adamw": {1e-4: 1e-5, 2e-4: 4.9e-5, 3e-4: 8.5e-5}, "muon": {1e-3: 3e-4, 5e-4: 5.9e-5, 3e-4: 2.8e-5}},
    "520m": {"adamw": {1e-4: 3e-6, 2e-4: 1.1e-5, 3e-4: 2e-5}, "muon": {1e-3: 1e-4, 5e-4: 2.6e-5, 3e-4: 1.2e-5}},
    "1.2b": {"adamw": {1e-4: 3e-6, 2e-4: 9.1e-6, 3e-4: 1.6e-5}, "muon": {1e-3: 1e-4, 5e-4: 3.2e-5, 3e-4: 1.5e-5}},
}
# Part J searches its rates, so there a label is the real rate in units of the native one. First labels.
FIRST = {
    "130m": {"muon_at_adamw": 3.9e-4, "p1_at_adamw": 4e-4, "adamw_at_muon": 2.7e-4},
    "300m": {"muon_at_adamw": 1.7e-4, "p1_at_adamw": 1.6e-4, "p05_at_adamw": 1.3e-4,
             "p025_at_adamw": 1.2e-4, "adamw_at_muon": 6.1e-4},
    "520m": {"muon_at_adamw": 2.2e-4, "p1_at_adamw": 1.9e-4, "adamw_at_muon": 4.7e-4},
    "1.2b": {"muon_at_adamw": 2.8e-4, "p1_at_adamw": 2e-4, "adamw_at_muon": 3.8e-4},
}
# Part F holds the rate ladder of every width here, so part J leaves its own out.
EQUAL_BLOCKS = {s: ("core", "extra") if s == "300m" else ("core",) for s in SIZES}

# Part -> its frozen module and the variable through which that module reads its root.
PARTS = {"A": (sym, None), "B": (ch_dataswitch, "B"), "C": (ch_spectral, "P"), "D": (ch_swap, "W"), "F": (ch_rates, "R"),
         "G": (ch_edit, "G"), "H": (ch_bridge, "H"), "I": (ch_edit_adamw, "I"), "J": (ch_equal, "J")}
EDITS = ("G", "I")
SMOKED = ("B", "C", "D", "F", "H", "J")
BLOCKED = ("C", "D", "H")
# The work of a node in the order of its worth: (part, blocks). The edits stand before part F, whose end
# points they read, so that they start as soon as an order and mirror of F is complete. Part C closes each
# round, because the exact decompositions of its flattened arms are the slowest runs of all.
STAGES = (("J", ("core",)), ("G", None), ("I", None), ("F", None), ("A", None), ("D", ("core",)), ("B", None),
          ("H", ("core",)), ("C", ("core",)), ("J", ("extra",)), ("D", ("extra",)), ("H", ("extra",)), ("C", ("extra",)))
# Part J polls while it waits for a run of another GPU. Here it leaves instead, and the GPU takes other work.
class Waiting(Exception):
    pass


# Widths at which the exact decompositions of part C's extension are left out unless they are asked for.
LONG = ("520m", "1.2b")
ATTEMPTS, IDLE_SECONDS = 3, 300
BUSY = re.compile(r"^(START|EVALUATED|LOADED|DONE|DIVERGED|MATCH) ", re.M)


def family(optimizer):
    import torch
    return "adamw" if isinstance(optimizer, torch.optim.AdamW) else "muon"


def real(size, part, kind, label):
    """The real peak rate behind a label. Part J moves rates freely, the other parts know six labels."""
    table = RATES[size][kind]
    if part == "J":
        return label * (table[NATIVE[kind]] / NATIVE[kind])
    if label not in table:
        raise ValueError(f"No rate is registered for {kind} {label} at {size}")
    return table[label]


class Applied:
    """First optimizer of ch.mixed.step_model whose hidden groups take their real rates for the step only."""

    def __init__(self, inner, hidden, rate):
        self.inner, self.hidden, self.rate, self.last = inner, hidden, rate, {}

    @property
    def param_groups(self):
        return self.inner.param_groups

    def zero_grad(self, set_to_none=True):
        self.inner.zero_grad(set_to_none=set_to_none)

    def step(self):
        kept = []
        try:
            for o in self.hidden:
                kind = family(o)
                for g in o.param_groups:
                    label, peak = g["lr"], g["initial_lr"]
                    kept.append((g, label))
                    g["lr"] = self.last[kind] = label * (self.rate(kind, peak) / peak)
            self.inner.step()
        finally:
            for g, label in kept:
                g["lr"] = label


@contextmanager
def rated(size, part):
    """Every update taken through ch.mixed.step_model uses the real rates of ``size`` and logs them."""
    old = ch.mixed.step_model

    def rate(kind, peak):
        return real(size, part, kind, peak)

    def step(model, tr, opts, sched, *args, **kwargs):
        first, aux = opts
        hidden = [s.optimizer for s in sched if s.optimizer is not aux]
        if not hidden or len(hidden) != len(sched) - 1:
            raise ValueError("The hidden and the auxiliary optimizers cannot be told apart")
        outer = Applied(first, hidden, rate)
        row = old(model, tr, (outer, aux), sched, *args, **kwargs)
        if "applied" in row or not outer.last:
            raise ValueError("The real rates were not applied")
        return dict(row, applied=dict(outer.last))
    with patch.object(ch.mixed, "step_model", step):
        yield


def scale(size):
    """The pinned Muon-pretrained base of a width and how it is trained."""
    group = size + "-muon"
    b = ch.sources.GROUPS[group]
    base = dict(repo=b["repo"], revision=b["revision"], subfolder="", sha256=b["sha256"])
    if b["size"] != size or b["pretrain"] != "muon" or base["sha256"]["tokenizer.json"] != ch.run.TOKENIZER:
        raise ValueError("Incompatible base or tokenizer")
    return dict(group=group, base=base, microbatch=ch_equal.MICRO[size], global_batch=64, eval_batch=ch.BATCH,
                hidden_matrices=224, lr_policy="labels of the frozen code, real rates in the entry mbase")


def entry(size, part):
    """What a plan of this part says beyond the frozen one."""
    rates = {k: [[label, rate] for label, rate in v.items()] for k, v in RATES[size].items()}
    return dict(version=VERSION, size=size, part=part, scale=scale(size), rates=rates,
                rule="a label times native rate over native label" if part == "J" else "the listed rate of a label",
                code=probes.sha(Path(__file__)))


@contextmanager
def width(size, part):
    """Run the frozen module of ``part`` on the base of ``size``.

    The registration, the plan and its check are always built on the original 300M names, because they
    describe the data. Only what loads a base or takes an update sees the base of ``size``.
    """
    module = PARTS[part][0]
    block = scale(size)
    original = dict(group=ch.mixed.GROUP, checked=ch.tt.checked, build=module.build_plan, bound=ch_equal.bound)

    def frozen(fn, *args):
        with patch.object(ch.mixed, "GROUP", original["group"]), patch.object(ch.tt, "checked", original["checked"]):
            return fn(*args)

    def build(*args):
        plan = frozen(original["build"], *args)
        if part == "A":
            plan = dict(plan, schema=2, scale=dict(block, monitor_batch=8))
        return dict(plan, mbase=entry(size, part))

    def checked(t):
        # The runners compare the base they load with the one of the registration they are given.
        return dict(frozen(original["checked"], t), base=block["base"])
    with patch.object(module, "build_plan", build):
        if part == "J":
            # Part J binds its base by itself, run by run, and reads these names when it lists its tasks.
            def leave(seconds):
                raise Waiting
            with patch.object(ch_equal, "scale", lambda s, training: scale(s)), patch.object(ch_equal, "FIRST", FIRST), \
                    patch.object(ch_equal, "DEFAULT", EQUAL_BLOCKS), rated(size, part), \
                    patch.object(ch_equal, "time", SimpleNamespace(time=time.time, sleep=leave)):
                yield
        elif part == "A":
            with rated(size, part):
                yield
        else:
            with original["bound"](block), patch.object(ch.tt, "checked", checked), rated(size, part):
                yield


def root(size, part):
    """Root of one part at one width. Part J adds the width to the path it is given."""
    return Path(os.environ["MBASE"]).resolve() / size / part / (size if part == "J" else "")


def call(size, part, *args):
    """The command line of the frozen module, in its own variables."""
    module, name = PARTS[part]
    env = {name: str(root(size, part).parent if part == "J" else root(size, part))}
    if part in EDITS:
        env["R"] = str(root(size, "F"))
    args = [*args, *(("--size", size) if part == "J" else ())]
    with width(size, part), patch.dict(os.environ, env), patch.object(sys, "argv", [module.__name__, *map(str, args)]):
        module.main()


def check_base(size):
    """Every file of the base against its digest, and the shape the runners expect."""
    from safetensors import safe_open
    from transformers import AutoTokenizer
    block = scale(size)
    base, receipt = ch.sources.stage(block["group"], "base")
    cfg = ch.run.load(base / "config.json")
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, use_fast=True)
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as f:
        count = sum(k.startswith("model.layers.") and len(f.get_slice(k).get_shape()) == 2 for k in f.keys())
    if (receipt != block["base"] or cfg["model_type"] != "llama" or cfg["num_hidden_layers"] != 32
            or count != block["hidden_matrices"] or not tok.is_fast or tok.eos_token_id != 128001):
        raise ValueError("Incompatible weights or model configuration " + size)
    print("base", block["group"], "hidden size", cfg["hidden_size"], "microbatch", block["microbatch"], flush=True)


def prepare_switch(size):
    """Part A has no width of its own at 300M, so its plan is registered here: the 300M switch on another base."""
    c, t, source = root(size, "A"), Path(os.environ["T"]).resolve(), Path(os.environ["S"]).resolve()
    (c / "panels").mkdir(parents=True, exist_ok=True)
    for name in ("input_plan.json", "grid.json.gz"):
        if not (c / name).exists():
            shutil.copyfile(source / name, c / name)
    with width(size, "A"):
        plan = sym.build_plan(c, t)
    for name in plan["inputs"]["transfer"]:
        if not (c / "panels" / (name + ".json.gz")).exists():
            shutil.copyfile(source / "panels" / (name + ".json.gz"), c / "panels" / (name + ".json.gz"))
        panel = ch.get_panel(c, plan["inputs"], "transfer", name)
        if len(panel["transfer"]) != 512 or len(panel["monitor"]) != 256:
            raise ValueError("Unexpected panel size " + name)
    if len(ch.get_panel(c, plan["inputs"], "grid")["rows"]) != 2048:
        raise ValueError("Unexpected grid size")
    dst = c / "plan.json"
    if dst.exists() and D(ch.run.load(dst)) != D(plan):
        raise ValueError("Incompatible existing plan")
    ch.run.save(dst, plan)
    print("verified", D(plan), len(plan["jobs"]), "parents", flush=True)


def prepare(sizes):
    """Check the bases, then register every part of every width. CPU only."""
    for size in sizes:
        check_base(size)
    for size in sizes:
        for part in PARTS:
            print("PREPARE", size, part, flush=True)
            prepare_switch(size) if part == "A" else call(size, part, "prepare")
    print("PREPARED", *sizes, flush=True)


def work(size, part, blocks):
    """Run tasks of one part at one width until none is free. The device is the one this process sees."""
    if part == "A":
        q, t = (Path(os.environ[n]).resolve() for n in ("Q", "T"))
        c = root(size, "A")
        with width(size, "A"):
            plan = ch.run.load(c / "plan.json")
            if D(plan) != D(sym.build_plan(c, t)):
                raise ValueError("Queue protocol mismatch")
            sym.worker(q, t, c, plan, output=c)
        return
    args = ["worker"]
    if blocks and (part == "J" or part in BLOCKED):
        args += ["--blocks", *blocks]
    # Only the end points of part F are read again, by parts G and I.
    if part in ("D", "J"):
        args.append("--no-weights")
    try:
        call(size, part, *args)
    except Waiting:
        print("WAITING for runs of other workers", flush=True)


def expected(size, part, blocks):
    """Files of which one must exist for every task of a stage: a list of alternatives for each task."""
    c = root(size, part)
    plan = ch.run.load(c / "plan.json")
    if part in EDITS:
        return [[c / "runs" / n / "done.json"] for n in plan["units"]]
    jobs = plan["tasks" if part == "J" else "jobs"]
    out = []
    for key, e in jobs.items():
        if blocks and e["block"] not in blocks:
            continue
        ends = [c / "runs" / key / "done.json", c / "runs" / key / "diverged.json"]
        out.append([c / "tasks" / key / "match.json"] if e.get("kind") == "matched" else ends)
    return out


def finished(size, part, blocks):
    todo = expected(size, part, blocks)
    return sum(any(p.exists() for p in ends) for ends in todo), len(todo)


def stages(sizes, long=False):
    """(size, part, blocks) in the order of the work. One part goes through all widths before the next one starts."""
    out = []
    for part, blocks in STAGES:
        for size in sizes:
            if part == "J" and blocks[0] not in EQUAL_BLOCKS[size]:
                continue
            if (part, blocks) == ("C", ("extra",)) and size in LONG and not long:
                continue
            out.append((size, part, blocks))
    return out


def status(sizes, long=False):
    """Counts only. Nothing here opens a readout."""
    left = 0
    for size, part, blocks in stages(sizes, long):
        done, total = finished(size, part, blocks)
        bad = len(list((root(size, part) / "runs").glob("*/diverged.json"))) if part not in EDITS else 0
        left += total - done
        print(f"{size:5s} {part} {'+'.join(blocks or ('all',)):6s} {done:3d} / {total:3d}", f"diverged {bad}" if bad else "")
    print("ALL DONE" if not left else f"{left} tasks left", flush=True)
    return left


def command(action, size, part, blocks):
    out = [sys.executable, "-u", "-m", "tools.order_followup.ch_mbase", action, "--sizes", size, "--part", part]
    return out + (["--blocks", *blocks] if blocks else [])


def run_logged(cmd, gpu, log):
    """Run one process on one GPU. Returns its exit code and what it wrote."""
    log.parent.mkdir(parents=True, exist_ok=True)
    start = log.stat().st_size if log.exists() else 0
    with log.open("ab") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))).returncode
    with log.open("rb") as f:
        f.seek(start)
        return code, f.read().decode("utf-8", "replace")


def drive(gpu, slot, slots, todo, logs, say, idle, lock, pause=IDLE_SECONDS, run=run_logged):
    """Keep one GPU at the first stage that has work until every stage is finished, given up or out of reach.

    ``idle`` holds the GPUs that found nothing to do in their last look at all stages. When it holds all
    of them, what is left waits for a run that nobody can supply, and the GPUs stop.
    """
    failed, given_up = {}, set()
    while True:
        with lock:
            idle.discard(slot)
        ran, left = False, []
        for stage in todo:
            done, total = finished(*stage)
            if done == total:
                continue
            left.append(stage)
            if stage in given_up:
                continue
            size, part, blocks = stage
            name = f"{size}-{part}" + (f"-{blocks[0]}" if blocks else "")
            began = time.time()
            code, text = run(command("worker", *stage), gpu, logs / f"gpu{gpu}-{name}.log")
            if code:
                # Failures in a row, without a task finished in between.
                before, tries = failed.get(stage, (done, 0))
                tries = tries + 1 if before == done else 1
                failed[stage] = (done, tries)
                say(f"FAILED gpu {gpu} {name} exit {code}, attempt {tries} of {ATTEMPTS}: " + (text.strip().splitlines() or [""])[-1][:300])
                if tries >= ATTEMPTS:
                    given_up.add(stage)
            if BUSY.search(text):
                say(f"gpu {gpu} {name} ran {(time.time() - began) / 3600:.2f} h, now {' / '.join(map(str, finished(*stage)))}")
                # A stage nearer the top may have become ready.
                ran = True
                break
        if ran:
            continue
        with lock:
            idle.add(slot)
            over = set(left) <= given_up or len(idle) == slots
        if over:
            say(f"gpu {gpu} stopped" + (f", not finished: {' '.join(f'{s}-{p}' for s, p, _ in left)}" if left else ""))
            return
        time.sleep(pause)


def node(sizes, gpus, long):
    """Work through every stage on the given GPUs. Started again, it goes on where the runs on disk stand."""
    logs = Path(os.environ["MBASE"]).resolve() / "logs"
    todo, idle, lock = stages(sizes, long), set(), threading.Lock()
    status(sizes, long)
    logs.mkdir(parents=True, exist_ok=True)

    def say(text):
        with lock:
            line = time.strftime("%m-%d %H:%M:%S ") + text
            print(line, flush=True)
            with (logs / "node.log").open("a") as f:
                f.write(line + "\n")

    def one(slot, gpu):
        try:
            drive(gpu, slot, len(gpus), todo, logs, say, idle, lock)
        except Exception as e:  # noqa: BLE001
            say(f"gpu {gpu} LOST ITS LOOP {e!r}")
            with lock:
                idle.add(slot)
    say(f"{len(todo)} stages on GPUs {gpus}")
    threads = [threading.Thread(target=one, args=x) for x in enumerate(gpus)]
    for x in threads:
        x.start()
    for x in threads:
        x.join()
    left = status(sizes, long)
    say("NODE DONE" if not left else f"NODE STOPPED with {left} tasks left. See the logs of the stages that failed.")
    return left


def smoke(sizes, gpus):
    """A few real updates and readouts of every part that trains and has a smoke test, spread over the GPUs."""
    logs = Path(os.environ["MBASE"]).resolve() / "logs"
    queue, lock, bad = [(size, part) for size in sizes for part in SMOKED], threading.Lock(), []

    def loop(gpu):
        while True:
            with lock:
                if not queue:
                    return
                size, part = queue.pop(0)
            began = time.time()
            code, text = run_logged(command("smoke", size, part, None), gpu, logs / f"smoke-{size}-{part}.log")
            passed = text.count("SMOKE PASSED")
            with lock:
                ok = code == 0 and passed > 0
                print("SMOKE", size, part, "OK" if ok else f"FAILED exit {code}", f"{passed} passed", round(time.time() - began), "s", flush=True)
                if not ok:
                    bad.append(f"{size}-{part}")
    threads = [threading.Thread(target=loop, args=(g,)) for g in gpus]
    for x in threads:
        x.start()
    for x in threads:
        x.join()
    print("ALL SMOKE TESTS PASSED" if not bad else "FAILED: " + " ".join(sorted(bad)), flush=True)
    return len(bad)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("prepare", "smoke", "node", "worker", "status"))
    parser.add_argument("--sizes", nargs="+", choices=SIZES, required=True)
    parser.add_argument("--gpus", nargs="+", type=int, help="physical indices, for node and smoke")
    parser.add_argument("--long", action="store_true", help="also run the extension of part C at 520m and 1.2b")
    parser.add_argument("--part", choices=tuple(PARTS), help="one part, for worker and smoke on the GPU this process sees")
    parser.add_argument("--blocks", nargs="+", choices=("core", "extra"))
    args = parser.parse_args()
    if len(set(args.sizes)) != len(args.sizes) or len(set(args.gpus or ())) != len(args.gpus or ()):
        raise ValueError("A width or a GPU is given twice")
    if args.action == "prepare":
        prepare(args.sizes)
    elif args.action == "status":
        status(args.sizes, args.long)
    elif args.part:
        if len(args.sizes) != 1 or args.action == "node":
            raise ValueError("One part runs at one width, with worker or smoke")
        if args.action == "smoke":
            call(args.sizes[0], args.part, "smoke")
        else:
            work(args.sizes[0], args.part, args.blocks)
    elif not args.gpus or args.action == "worker":
        raise ValueError("Give --gpus for node and smoke, or --part")
    else:
        sys.exit(1 if (smoke(args.sizes, args.gpus) if args.action == "smoke" else node(args.sizes, args.gpus, args.long)) else 0)


if __name__ == "__main__":
    main()
