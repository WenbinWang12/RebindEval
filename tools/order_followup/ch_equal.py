"""Runs that end at the hidden displacement of the other optimizer, at four widths.

See FOLLOWUP_20261231_J.md, part J. Parts C and F compared optimizers "at equal displacement" by
interpolating between runs at fixed peak rates. Here the runs themselves end there. In every training
order and mirror the two native cells run first, AdamW at 1e-4 and Muon at 1e-3. A matched cell then
repeats the whole run of 682 updates at another peak rate until its hidden displacement at step 682
lies within 1% of that of its reference in the same order and mirror. Only the peak rate changes. It
follows from the displacements of the earlier runs by a fixed rule, and no evaluation enters it.

Every run is a run of the frozen code of part F (AdamW, Muon) or of part C (the exact-SVD family),
with its seven readouts. At 130M, 520M and 1.2B the same code trains the pinned AdamW-pretrained base
of that width at the microbatch of part A.
"""
import argparse
from contextlib import contextmanager
import gc
import math
import os
from pathlib import Path
import shutil
import sys
import time

from . import ch_rates as rt, ch_run as ch, ch_spectral as sp, ch_symmetric as sym, probes
from .ch_equal_rule import EXPONENT, EXPONENT_RANGE, MAX_RUNS, SPAN, TOLERANCE, last_exponent, next_rate, start_rate, within

D = ch.D
HERE = Path(__file__).resolve().parent
VERSION = "ch-equal-v1"
STEPS, WARMUP, AUX, NODES = rt.STEPS, rt.WARMUP, rt.AUX, rt.NODES
# Microbatch of every width: 16 as in the 300M runs, and those of part A.
MICRO = {"300m": 16, "130m": 16, "520m": 8, "1.2b": 4}
# The two native cells. A matched cell is brought to the displacement of one of them.
REFERENCE = {"adamw_ref": ("adamw", 1e-4), "muon_ref": ("muon", 1e-3)}
# Matched cell -> (hidden optimizer, its reference).
MATCHED = {"muon_at_adamw": ("muon", "adamw_ref"), "p1_at_adamw": ("p1", "adamw_ref"),
           "p05_at_adamw": ("p05", "adamw_ref"), "p025_at_adamw": ("p025", "adamw_ref"),
           "adamw_at_muon": ("adamw", "muon_ref")}
# The first peak rate of every matched cell that a width runs. At 300M it comes from the displacements
# that parts C and F returned. At the other widths it is that rate moved by the square root of the
# width ratio, and no run of those widths has entered it. The search corrects a poor first rate.
FIRST = {"300m": {"muon_at_adamw": 4.5e-4, "p1_at_adamw": 4.1e-4, "p05_at_adamw": 3.47e-4, "p025_at_adamw": 3.27e-4,
                  "adamw_at_muon": 2.33e-4},
         "130m": {"muon_at_adamw": 3.6e-4, "p1_at_adamw": 3.3e-4, "adamw_at_muon": 2.9e-4},
         "520m": {"muon_at_adamw": 5.3e-4, "p1_at_adamw": 4.8e-4, "adamw_at_muon": 2.0e-4},
         "1.2b": {"muon_at_adamw": 6.6e-4, "p1_at_adamw": 6.0e-4, "adamw_at_muon": 1.6e-4}}
# AdamW at the two larger rates of part F, on the core orders.
FIXED = {"adamw_lr2e-4": ("adamw", 2e-4), "adamw_lr3e-4": ("adamw", 3e-4)}
# The four orders of the 300M switch, one per rotation in each block, as in part D.
ORDERS = {"core": (2026122801, 2026122802), "extra": (2026122803, 2026122804)}
BLOCKS = ("core", "ladder", "extra")
# Part F holds the ladder of the 300M base. The other widths have no extension unless it is asked for.
DEFAULT = {"300m": ("core", "extra"), "130m": ("core", "ladder"), "520m": ("core", "ladder"), "1.2b": ("core", "ladder")}
KINDS = ("reference", "matched", "fixed")
# The unit whose accepted rate starts the other units of a cell.
PILOT = "k0-s2026122801-m0"
# Cells whose accepted end point is kept, for edits like those of part G. Only the code of part F keeps weights.
KEPT = ("adamw_ref", "muon_ref", "muon_at_adamw", "adamw_at_muon")
POLL_SECONDS = 60


def unit(e):
    return f"k{e['rotation']}-s{e['seed']}-m{e['mirror']}"


def tasks(size):
    """Every cell of every order and mirror: name -> what it runs. A matched task may take several runs."""
    out = {}
    for block, orders in ORDERS.items():
        for seed in orders:
            k = 2 * (ch.tt.SEEDS.index(seed) % 2)
            for m in (0, 1):
                head = dict(rotation=k, seed=seed, mirror=m)
                name = unit(head)
                for cell, (arm, lr) in REFERENCE.items():
                    out[f"{name}-{cell}"] = dict(head, block=block, cell=cell, kind="reference", arm=arm, lr=lr)
                for cell, first in FIRST[size].items():
                    arm, target = MATCHED[cell]
                    out[f"{name}-{cell}"] = dict(head, block=block, cell=cell, kind="matched", arm=arm, target=target,
                                                 first=first)
                if block == "core":
                    for cell, (arm, lr) in FIXED.items():
                        out[f"{name}-{cell}"] = dict(head, block="ladder", cell=cell, kind="fixed", arm=arm, lr=lr)
    return out


def scale(size, training):
    """The base of a width and how it is trained, as part A registered it for the three new widths."""
    group = size + "-adamw"
    b = ch.sources.GROUPS[group]
    base = dict(repo=b["repo"], revision=b["revision"], subfolder="", sha256=b["sha256"])
    if (b["size"] != size or b["pretrain"] != "adamw" or base["sha256"]["tokenizer.json"] != ch.run.TOKENIZER
            or 64 % MICRO[size]):
        raise ValueError("Incompatible base, tokenizer or batch")
    if size == "300m" and (group != ch.mixed.GROUP or base != training["base"]):
        raise ValueError("The 300M base is not the registered one")
    return dict(group=group, base=base, microbatch=MICRO[size], global_batch=64, eval_batch=ch.BATCH, hidden_matrices=224,
                lr_policy="the two native rates of the 300M runs at every width, no tuning")


@contextmanager
def bound(block):
    """Let the frozen 300M runners train the base of ``block``, the scale entry of a plan.

    Those runners read the base through ch.mixed.GROUP and ch.sources.stage, and take every update
    through ch.mixed.step_model at a microbatch of 16. Inside this context the three names lead to
    the base and the microbatch of the plan, and to nothing else. The caller hands the runner a
    registration whose base is that of the plan.
    """
    group, base, micro = block["group"], block["base"], block["microbatch"]
    old = ch.mixed.GROUP, ch.mixed.step_model, ch.sources.stage
    used = dict(staged=0, updates=0)

    def stage(name, arm):
        if (name, arm) != (group, "base"):
            raise ValueError(f"A frozen runner asked for {name}/{arm} in a run of {group}")
        folder, receipt = old[2](name, arm)
        if receipt != base:
            raise ValueError("Base checkpoint differs from the plan")
        used["staged"] += 1
        return folder, receipt

    def step(model, tr, opts, sched, encoded, ids, pad, device, **kwargs):
        used["updates"] += 1
        return old[1](model, tr, opts, sched, encoded, ids, pad, device, micro=micro)
    ch.mixed.GROUP, ch.mixed.step_model, ch.sources.stage = group, step, stage
    try:
        yield used
    finally:
        ch.mixed.GROUP, ch.mixed.step_model, ch.sources.stage = old


def build_plan(c, t, size):
    inputs = ch.run.load(c / "input_plan.json")
    training = ch.tt.checked(t)
    if D(inputs) != sym.INPUT_PLAN or D(inputs["spec"]) != D(ch.specification(training)):
        raise ValueError("Frozen 300M recipe or instrumentation changed")
    todo = tasks(size)
    stems = sorted({unit(e) for e in todo.values()})
    if (len(stems) != 8 or set(stems) != set(inputs["transfer"]) or PILOT not in stems
            or any(sorted({e["rotation"] for e in todo.values() if e["seed"] in orders}) != [0, 2]
                   for orders in ORDERS.values())):
        raise ValueError("Expected the four orders and two mirrors of the 300M switch")
    return dict(schema=1, experiment=VERSION, size=size, scale=scale(size, training), prior=sym.INPUT_PLAN, tasks=todo,
                default_blocks=list(DEFAULT[size]), pilot=PILOT, nodes=list(NODES),
                panels=dict(grid=inputs["grid"], transfer={s: inputs["transfer"][s] for s in stems}),
                code={n: probes.sha(HERE / (n + ".py")) for n in ("ch_equal", "ch_equal_rule", "ch_rates", "ch_spectral",
                                                                 "ch_spectral_optim", "ch_swap", "ch_swap_optim")},
                factor=[rt.factor(i) for i in range(STEPS)], aux_lr=AUX, warmup=WARMUP, steps=STEPS,
                tolerance=TOLERANCE, max_runs=MAX_RUNS, exponent=dict(first=EXPONENT, range=list(EXPONENT_RANGE)), span=SPAN,
                kept=list(KEPT),
                evaluation="steps 155..620: pair grid 2048 + transfer 512 + training M 256; step 682: full grid",
                policy="one hidden optimizer on the 224 hidden matrices for 682 updates; adamw and muon by the code of part F, "
                       "p1, p05 and p025 by the code of part C; aux AdamW 3e-5",
                search="a matched cell is run again at another peak rate until its displacement at step 682 is within the "
                       "tolerance of that of its reference in the same order and mirror; the rate follows from the "
                       "displacements of its own earlier runs and of the pilot unit, never from a readout",
                endpoint="step 682, Rebind: matched cell minus the cell whose displacement it has")


def checked(c, t, plan):
    if D(plan) != D(build_plan(c, t, plan["size"])):
        raise ValueError("Queue protocol mismatch")
    training = ch.tt.checked(t)
    # The frozen runners compare the base they load with the one of the registration they are given.
    return dict(training, base=plan["scale"]["base"])


def prepare(q, t, c, source, size):
    """Copy the frozen grid and panels, check the base of the width and register the plan. Needs PyTorch, not a GPU."""
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    sys.path.insert(0, str(probes.VT))
    import train_surface as tr
    c.mkdir(parents=True, exist_ok=True)
    for name in ("input_plan.json", "grid.json.gz"):
        if not (c / name).exists():
            shutil.copyfile(source / name, c / name)
    plan = build_plan(c, t, size)
    (c / "panels").mkdir(exist_ok=True)
    for name in plan["panels"]["transfer"]:
        if not (c / "panels" / (name + ".json.gz")).exists():
            shutil.copyfile(source / "panels" / (name + ".json.gz"), c / "panels" / (name + ".json.gz"))
        panel = ch.get_panel(c, plan["panels"], "transfer", name)
        if len(panel["transfer"]) != 512 or len(panel["monitor"]) != 256:
            raise ValueError("Unexpected panel size " + name)
    if len(ch.get_panel(c, plan["panels"], "grid")["rows"]) != 2048:
        raise ValueError("Unexpected grid size")
    training = ch.tt.checked(t)
    for name, e in plan["tasks"].items():
        if e["cell"] == "adamw_ref" and e["mirror"] == 0:
            _, ids = ch.curriculum(q, training, e)
            print("order", e["seed"], "rotation", e["rotation"], len(ids), "events", flush=True)
    # The recorded rates must equal the trainer's own scheduler at every step. A searched rate cannot
    # be checked here, and every run checks its own rate at every update.
    peaks = {e["lr"] for e in plan["tasks"].values() if "lr" in e} | {e["first"] for e in plan["tasks"].values() if "first" in e}
    for peak in (*sorted(peaks), AUX):
        o = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=peak)
        s = tr._scheduler(o, WARMUP, STEPS)
        for i in range(STEPS):
            if s.last_epoch != i or o.param_groups[0]["lr"] != peak * rt.factor(i):
                raise ValueError(("schedule", peak, i))
            o.step()
            s.step()
    block = plan["scale"]
    base, receipt = ch.sources.stage(block["group"], "base")
    cfg = ch.run.load(base / "config.json")
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, use_fast=True)
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as f:
        count = sum(k.startswith("model.layers.") and len(f.get_slice(k).get_shape()) == 2 for k in f.keys())
    if (receipt != block["base"] or cfg["model_type"] != "llama" or count != 7 * cfg["num_hidden_layers"]
            or count != block["hidden_matrices"] or not tok.is_fast or tok.eos_token_id != 128001):
        raise ValueError("Incompatible weights or model configuration " + size)
    dst = c / "plan.json"
    if dst.exists() and D(ch.run.load(dst)) != D(plan):
        raise ValueError("Incompatible existing plan")
    ch.run.save(dst, plan)
    kinds = {k: sum(e["kind"] == k for e in plan["tasks"].values()) for k in KINDS}
    print("verified", size, D(plan), kinds, "tasks, hidden size", cfg["hidden_size"], "microbatch", block["microbatch"],
          flush=True)


def moved(plan, result):
    """Hidden displacement of a finished run at its last step."""
    return result[f"step_{plan['nodes'][-1]}"]["displacement"]["norm"]


def run_one(q, t, c, plan, training, key, exp, device, stamp, keep, smoke=False):
    """One run of the frozen code under ``key``. Returns its result, or None when its training failed."""
    path = c / ("smoke" if smoke else "runs") / key
    path.mkdir(parents=True, exist_ok=True)
    done = path / "done.json"
    if done.exists() and not smoke:
        old = ch.run.load(done)
        if old["meta"]["plan"] != D(plan) or old["meta"]["experiment"] != exp:
            raise ValueError("A finished run differs from the one that is due: " + key)
        return old["result"]
    if (path / "diverged.json").exists() and not smoke:
        return None
    meta = dict(stamp, plan=D(plan), key=key, experiment=exp, start=time.time())
    print("START", key, exp["arm"], exp["lr"], meta["plan"], plan["scale"]["group"], flush=True)
    if not smoke:
        ch.run.save(path / "running.json", meta)
    try:
        with bound(plan["scale"]) as used:
            if exp["arm"] in ("adamw", "muon"):
                result = rt.train(q, t, c, training, plan, key, path, device, meta, smoke=smoke, keep=keep)
            else:
                result = sp.train(q, t, c, training, plan, key, path, device, meta, smoke=smoke)
    except (ValueError, RuntimeError, FloatingPointError) as e:
        if smoke or not rt.diverged(e):
            raise
        # A rate at which the training itself fails is an outcome. It is recorded and not tried again.
        ch.run.save(path / "diverged.json", dict(meta=meta, end=time.time(), error=repr(e)))
        (path / "resume.pt").unlink(missing_ok=True)
        print("DIVERGED", key, repr(e), flush=True)
        return None
    if not used["staged"]:
        raise ValueError("The frozen runner did not load the base of the plan")
    ch.run.save(path / ("smoke.json" if smoke else "done.json"), dict(meta=meta, end=time.time(), result=result, bound=used))
    (path / "resume.pt").unlink(missing_ok=True)
    print("DONE", key, flush=True)
    return result


def search(q, t, c, plan, training, name, device, stamp, weights):
    """The runs of one matched task. Returns "ran" when it ended here, "waiting" when a run it needs is not there yet."""
    task = plan["tasks"][name]
    head = unit(task)
    ref_key = f"{head}-{task['target']}"
    ref = c / "runs" / ref_key
    record = c / "tasks" / name / "match.json"

    target = None

    def close(accepted, history, reason):
        out = dict(task=name, cell=task["cell"], unit=head, reference=ref_key, target=target, accepted=accepted, reason=reason,
                   history=history, exponent=last_exponent([(h["rate"], h["displacement"]) for h in history]), plan=D(plan))
        if accepted is not None:
            h = history[accepted - 1]
            out.update(key=f"{name}-i{accepted}", rate=h["rate"], displacement=h["displacement"], ratio=h["ratio"])
        ch.run.save(record, out)
        print("MATCH", name, "accepted run", accepted, reason, [round(h["ratio"], 4) for h in history], flush=True)
        return "ran"
    if (ref / "diverged.json").exists():
        return close(None, [], "the training of the reference failed")
    if not (ref / "done.json").exists():
        return "waiting"
    pilot = None
    if head != plan["pilot"]:
        p = c / "tasks" / f"{plan['pilot']}-{task['cell']}" / "match.json"
        if not p.exists():
            return "waiting"
        pilot = ch.run.load(p)
    target = moved(plan, ch.run.load(ref / "done.json")["result"])
    first, history = task["first"], []
    rate = start_rate(first, pilot, target)
    keep = weights and task["cell"] in plan["kept"]
    for n in range(1, plan["max_runs"] + 1):
        key = f"{name}-i{n}"
        exp = dict({k: task[k] for k in ("rotation", "seed", "mirror", "block", "cell", "arm")}, lr=rate, iteration=n)
        result = run_one(q, t, c, plan, training, key, exp, device, stamp, keep)
        gc.collect()
        if result is None:
            return close(None, history, f"the training of run {n} failed")
        far = moved(plan, result)
        history.append(dict(iteration=n, rate=rate, displacement=far, ratio=far / target))
        if within(far, target, plan["tolerance"]):
            return close(n, history, "within the tolerance")
        # The end point of a run that is not accepted is never read.
        (c / "runs" / key / rt.WEIGHTS).unlink(missing_ok=True)
        rate = next_rate([(h["rate"], h["displacement"]) for h in history], target, first,
                         pilot.get("exponent") if pilot else None)
        if any(math.isclose(rate, h["rate"], rel_tol=1e-9) for h in history):
            return close(None, history, "the rule gives a rate that was already run")
    return close(None, history, "no run within the tolerance")


def advance(q, t, c, plan, training, name, device, stamp, weights):
    """Take one task as far as it can go. Returns "finished", "ran" or "waiting"."""
    task = plan["tasks"][name]
    if task["kind"] == "matched":
        if (c / "tasks" / name / "match.json").exists():
            return "finished"
        return search(q, t, c, plan, training, name, device, stamp, weights)
    path = c / "runs" / name
    if (path / "done.json").exists() or (path / "diverged.json").exists():
        if (path / "done.json").exists() and ch.run.load(path / "done.json")["meta"]["plan"] != D(plan):
            raise ValueError("Invalid run receipt " + name)
        return "finished"
    exp = {k: task[k] for k in ("rotation", "seed", "mirror", "block", "cell", "arm", "lr")}
    run_one(q, t, c, plan, training, name, exp, device, stamp, weights and task["cell"] in plan["kept"])
    gc.collect()
    return "ran"


def order(plan, blocks):
    """The tasks of the chosen blocks: references, then matched cells with the pilot unit first, then fixed rates."""
    seeds = [s for orders in ORDERS.values() for s in orders]
    cells = [*REFERENCE, *MATCHED, *FIXED]

    def priority(name):
        e = plan["tasks"][name]
        return (BLOCKS.index(e["block"]), KINDS.index(e["kind"]), unit(e) != plan["pilot"], seeds.index(e["seed"]),
                e["mirror"], cells.index(e["cell"]))
    return sorted((n for n, e in plan["tasks"].items() if e["block"] in blocks), key=priority)


def worker(q, t, jobs, weights):
    """Run tasks until none is left. ``jobs`` lists (root, plan, blocks) of one or more widths, the preferred one first.

    A task is taken from the first width that has one ready, so a worker never waits at one width
    while another has work.
    """
    import fcntl
    import torch
    import transformers
    jobs = [(c, plan, order(plan, blocks), checked(c, t, plan)) for c, plan, blocks in jobs]
    device = ch.run.setup()
    stamp = dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), transformers=transformers.__version__,
                 worker=os.environ.get("GPUQ_JOB", "unknown"))
    idle = 0
    while True:
        ran, waiting, busy = False, [], 0
        for c, plan, names, training in jobs:
            for name in names:
                folder = c / "tasks" / name
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / "lock").open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        busy += 1
                        continue
                    state = advance(q, t, c, plan, training, name, device, stamp, weights)
                if state == "ran":
                    ran = True
                    break
                if state == "waiting":
                    waiting.append(f"{plan['size']}:{name}")
            if ran:
                break
        if ran:
            # Start again from the top: a task that was waiting may be ready now.
            idle = 0
            torch.cuda.empty_cache()
            continue
        # A waiting task needs a run that another worker holds. Look again later, and give up after
        # three looks in which no worker held anything.
        idle = 0 if busy else idle + 1
        if waiting and idle < 3:
            time.sleep(POLL_SECONDS)
            continue
        if waiting:
            print("STOPPED, no run in progress can supply what these tasks wait for:", waiting, flush=True)
        else:
            print("No remaining unlocked tasks", flush=True)
        return


def smoke(q, t, c, plan):
    """A few real updates and readouts of each kind of optimizer at this width. Writes under smoke/, never under runs/."""
    import torch
    import transformers
    training = checked(c, t, plan)
    device = ch.run.setup()
    stamp = dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), transformers=transformers.__version__)
    cells = ["adamw_ref", "muon_at_adamw", "p1_at_adamw"] + [x for x in ("p05_at_adamw",) if x in FIRST[plan["size"]]]
    for cell in cells:
        name = f"{plan['pilot']}-{cell}"
        task = plan["tasks"][name]
        exp = dict({k: task[k] for k in ("rotation", "seed", "mirror", "block", "cell", "arm")},
                   lr=task["lr"] if "lr" in task else task["first"])
        began = time.time()
        result = run_one(q, t, c, plan, training, name, exp, device, stamp, True, smoke=True)
        print("SMOKE PASSED", name, plan["scale"]["group"], "seconds", round(time.time() - began, 1), "train_M",
              result["monitor"], result["displacement"], flush=True)
        gc.collect()
        torch.cuda.empty_cache()


def status(c, plan):
    for block in BLOCKS:
        names = [n for n, e in plan["tasks"].items() if e["block"] == block]
        fixed = [n for n in names if plan["tasks"][n]["kind"] != "matched"]
        print(block, "native and fixed-rate runs", sum((c / "runs" / n / "done.json").exists() for n in fixed), "/", len(fixed),
              "failed", sum((c / "runs" / n / "diverged.json").exists() for n in fixed))
        for cell in MATCHED:
            mine = [n for n in names if plan["tasks"][n]["cell"] == cell]
            got = [ch.run.load(c / "tasks" / n / "match.json") for n in mine if (c / "tasks" / n / "match.json").exists()]
            if mine:
                ok = [m for m in got if m["accepted"] is not None]
                print("  ", cell, "matched", len(ok), "/", len(mine), "not matched", len(got) - len(ok),
                      "runs", sum(len(m["history"]) for m in got),
                      "rates", sorted({float(f"{m['rate']:.4g}") for m in ok}),
                      "ratios", [round(m["ratio"], 4) for m in ok])
    print("runs on disk", len(list(c.glob("runs/*/done.json"))), "kept weights", len(list(c.glob("runs/*/" + rt.WEIGHTS))))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("prepare", "smoke", "worker", "status"))
    parser.add_argument("--size", nargs="+", choices=tuple(MICRO), default=["300m"],
                        help="one or more widths; a worker prefers them in the order given")
    parser.add_argument("--blocks", nargs="+", choices=BLOCKS, help="default: core and extra at 300m, core and ladder elsewhere")
    parser.add_argument("--no-weights", action="store_true", help="keep no end point")
    args = parser.parse_args()
    if len(set(args.size)) != len(args.size):
        raise ValueError("A width is given twice")
    q, t = (Path(os.environ[n]).resolve() for n in ("Q", "T"))
    roots = {size: Path(os.environ["J"]).resolve() / size for size in args.size}
    if args.action == "prepare":
        for size, c in roots.items():
            prepare(q, t, c, Path(os.environ["S"]).resolve(), size)
        return
    plans = {size: ch.run.load(c / "plan.json") for size, c in roots.items()}
    if any(plan["size"] != size for size, plan in plans.items()):
        raise ValueError("The plan in a root is of another width")
    if args.action == "worker":
        worker(q, t, [(roots[size], plans[size], args.blocks or DEFAULT[size]) for size in args.size], not args.no_weights)
        return
    for size, c in roots.items():
        if args.action == "smoke":
            smoke(q, t, c, plans[size])
        else:
            print("==", size, plans[size]["scale"]["group"])
            status(c, plans[size])


if __name__ == "__main__":
    main()
