"""Runs that end at the displacement of the other optimizer, on the main design of the paper.

See FOLLOWUP_20270101_K.md, part K. Part J did this on the mixed design, where half of the names of a
family rotate through two roles. Here the training data, the orders, the learning rates, the probes and
the scoring are those of the main VarTrace table, on four bases: 300M and 1.2B, each pretrained with
AdamW and with Muon. In every training block the two cells of the table run first. A matched cell then
repeats the whole run of 682 updates at another peak rate until its hidden displacement at step 682 lies
within 2% of that of its reference in the same block. Only the peak rate changes. It follows from the
displacements of the earlier runs by a fixed rule (ch_main_rule.py).

Every run is read twice: at step 682, and where its loss on the training probe first reaches 0.01, the
level of the equal-fit column of the table. Generation runs on accepted runs only.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from . import ch_rates as rt, ch_run as ch, ch_spectral as sp, ch_swap as sw, probes
from .ch_main_rule import EXPONENT, EXPONENT_RANGE, MAX_RUNS, SPAN, TOLERANCE, last_exponent, next_rate, start_rate, within
from ..role_followup import score

D = ch.D
HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
VERSION = "ch-main-v1"
STEPS, WARMUP, AUX, SEED = rt.STEPS, rt.WARMUP, rt.AUX, 20261022
# Steps at which the training probe is scored and the displacement is taken.
NODES = tuple(range(62, STEPS + 1, 31))
FIT = 0.01
GENERATION_BATCH = 64
SAVE_SECONDS = 600
WEIGHTS = sw.WEIGHTS
# The model states that are read: the node before the loss reaches FIT, the node that reaches it, step 682.
STATES = ("before", "after", "final")
# Base -> microbatch, the two rates of the main table and the first rate of every matched cell. The first
# rates follow from displacements on record. See the registration.
BASES = {
    "300m-adamw": dict(micro=16, adamw=1e-4, muon=1e-3,
                       first=dict(muon_at_adamw=4.6e-4, p1_at_adamw=4.2e-4, adamw_at_muon=2.3e-4)),
    "1.2b-adamw": dict(micro=4, adamw=3e-5, muon=3e-4,
                       first=dict(muon_at_adamw=2.45e-4, p1_at_adamw=1.82e-4, adamw_at_muon=3.7e-5)),
    "300m-muon": dict(micro=16, adamw=1e-5, muon=3e-4,
                      first=dict(muon_at_adamw=5.4e-5, p1_at_adamw=4.9e-5, adamw_at_muon=5.5e-5)),
    "1.2b-muon": dict(micro=4, adamw=3e-6, muon=1e-4,
                      first=dict(muon_at_adamw=2.9e-5, p1_at_adamw=2.2e-5, adamw_at_muon=1.0e-5)),
}
# The four blocks of the main table: block -> (rotation, order seed, digest of the schedule file).
BLOCKS = {
    "k0-o21": (0, 20261021, "7832b23b7d44528690868634b713dac46029d975cc6568fe00b42b5859c825b8"),
    "k0-o22": (0, 20261022, "c55863573778453d1c0fa69323fb1cbf66442e38672d11255c0cb56704128285"),
    "k2-o21": (2, 20261021, "338510ff688f607d86b1f983f3b40ff2ea562d63e8d2c18c8af37d4d8fcacd70"),
    "k2-o22": (2, 20261022, "5f7d7c1894022d398c2704d9d34c0bb7ae8f50ca760af701d6072ac9407c7217"),
}
# Digest of the token encodings of the distinct training rows of a rotation and the supervised tokens of
# one pass. All bases share one tokenizer. Two runs of 2026-12-18 on this design recorded the same values.
ENCODED = {0: ("e41a2ca0f1b0cb0b0acc3413ecc12f7d231357cd12e960871790559682e69c93", 2928432),
           2: ("ba0366c2959d5a558b07e7efc450e02558a21e6064e11543c8bc6ff4ec9cacb8", 2847070)}
REFERENCE = {"adamw_ref": "adamw", "muon_ref": "muon"}
# Matched cell -> (hidden optimizer, its reference). p1 is Muon's update with its singular values kept.
MATCHED = {"muon_at_adamw": ("muon", "adamw_ref"), "p1_at_adamw": ("p1", "adamw_ref"), "adamw_at_muon": ("adamw", "muon_ref")}
# The block whose accepted rate starts the other blocks of a cell.
PILOT = "k0-o21"
# The bases whose accepted end points are kept, for later edits of the weights.
KEPT = ("300m-adamw", "300m-muon")
POLL_SECONDS = 60
TASK = ("base", "block", "cell", "arm")


def tasks():
    """Every cell of every base and block: name -> what it runs. A matched task may take several runs."""
    out = {}
    for base, spec in BASES.items():
        for block in BLOCKS:
            for cell, arm in REFERENCE.items():
                out[f"{base}-{block}-{cell}"] = dict(base=base, block=block, cell=cell, kind="reference", arm=arm, lr=spec[arm])
            for cell, (arm, target) in MATCHED.items():
                out[f"{base}-{block}-{cell}"] = dict(base=base, block=block, cell=cell, kind="matched", arm=arm, target=target,
                                                     first=spec["first"][cell])
    return out


def registered(group):
    """The pinned checkpoint of a base."""
    b = ch.sources.GROUPS[group]
    base = dict(repo=b["repo"], revision=b["revision"], subfolder="", sha256=b["sha256"])
    if f"{b['size']}-{b['pretrain']}" != group or base["sha256"]["tokenizer.json"] != ch.run.TOKENIZER:
        raise ValueError("Incompatible base or tokenizer " + group)
    return base


def code():
    """Digests of everything that trains, scores or chooses a rate."""
    trainer = json.loads((probes.VT / "TRAINER_CODE_SHA256.json").read_bytes())["files"]
    for name, digest in trainer.items():
        if probes.sha(probes.VT / name) != digest:
            raise ValueError("Trainer file changed: " + name)
    files = [HERE / (n + ".py") for n in ("ch_main", "ch_main_rule", "ch_equal_rule", "ch_rates", "ch_run", "ch_spectral",
                                          "ch_spectral_optim", "ch_swap", "ch_transfer", "mixed", "probes")]
    files += [TOOLS / n for n in ("role_followup/score.py", "role_followup/sources.py", "role_followup/run.py",
                                  "open_adamw_vt/probes.py", "analysis/vt_rescore.py", "e4f_code/vartrace/vt_task.py",
                                  "e4f_code/vartrace/vt_generate.py")]
    return dict(trainer=trainer, files={p.relative_to(TOOLS).as_posix(): probes.sha(p) for p in files})


def build_plan():
    return dict(
        schema=1, experiment=VERSION, tasks=tasks(),
        bases={g: dict(base=registered(g), microbatch=s["micro"]) for g, s in BASES.items()},
        blocks={b: dict(rotation=k, order_seed=s, schedule_sha256=h) for b, (k, s, h) in BLOCKS.items()},
        encoded={str(k): list(v) for k, v in ENCODED.items()}, data=dict(probes.FILES), code=code(),
        nodes=list(NODES), fit=FIT, steps=STEPS, warmup=WARMUP, aux_lr=AUX, seed=SEED, global_batch=64,
        factor=[rt.factor(i) for i in range(STEPS)], generation_batch=GENERATION_BATCH, pilot=PILOT, kept=list(KEPT),
        tolerance=TOLERANCE, max_runs=MAX_RUNS, exponent=dict(first=EXPONENT, range=list(EXPONENT_RANGE)), span=SPAN,
        recipe="main VarTrace design, one pass; one hidden optimizer on the 224 hidden matrices; aux AdamW 3e-5; "
               "training TF32 SDPA, scoring FP32 eager, greedy, 256 tokens",
        search="a matched cell is run again at another peak rate until its displacement at step 682 is within the tolerance of "
               "that of its reference in the same block; the rate follows from displacements only",
        endpoint="Rebind, valid derivations, at step 682; and where the training probe first reaches the fit level")


def checked(plan):
    if D(plan) != D(build_plan()):
        raise ValueError("Queue protocol mismatch")
    return plan


def curriculum(data, block):
    """Training rows by ID and the event order of one block, checked against the registered files."""
    rotation, seed, digest = BLOCKS[block]
    path = data / "schedules" / f"schedule_k{rotation}_s{seed}.jsonl"
    if probes.sha(path) != digest or probes.sha(data / "train.jsonl") != probes.FILES["train.jsonl"]:
        raise ValueError("Training file mismatch " + block)
    events = probes.rows(path)
    ids = [e["id"] for e in events]
    rows = {r["id"]: r for r in probes.rows(data / "train.jsonl")}
    if (len(ids) != STEPS * 64 or any(e["position"] != i for i, e in enumerate(events))
            or any(rows[e["id"]]["name_mapping_sha256"] != e["name_mapping_sha256"] for e in events)):
        raise ValueError("Schedule does not match the training rows " + block)
    return rows, ids


def trainer():
    sys.path.insert(0, str(probes.VT))
    import train_surface as tr
    if Path(tr.__file__).resolve() != (probes.VT / "train_surface.py").resolve():
        raise ValueError("Unregistered trainer")
    return tr


def encode(tr, tok, data, block):
    """Token encodings of the rows of a block, equal to those of the earlier runs on this design."""
    rows, ids = curriculum(data, block)
    encoded = {}
    for rid in sorted(set(ids)):
        row = tr.encode_example(rows[rid], tok, max_context=2048, max_prompt_tokens=1024, max_target_tokens=768)
        encoded[rid] = {k: row[k] for k in ("input_ids", "labels")}
    digest, tokens = ENCODED[BLOCKS[block][0]]
    if D(encoded) != digest or sum(sum(x != -100 for x in encoded[i]["labels"][1:]) for i in ids) != tokens:
        raise ValueError("Token encodings differ from the earlier runs " + block)
    return encoded, ids


def prepare(root):
    """Generate the data, check the four bases and register the plan. Needs PyTorch, not a GPU."""
    import torch
    from safetensors import safe_open
    tr = trainer()
    root.mkdir(parents=True, exist_ok=True)
    data, plan = root / "vt", build_plan()
    if not data.exists():
        subprocess.run([sys.executable, str(probes.VT / "vt_generate.py"), "--out", str(data)], check=True)
    for name, digest in probes.FILES.items():
        if probes.sha(data / name) != digest:
            raise ValueError("VarTrace file mismatch: " + name)
    # The recorded rates must equal the trainer's own scheduler at every step. A searched rate cannot be
    # checked here, and every run checks its own rate at every update.
    for peak in sorted({e.get("lr", e.get("first")) for e in plan["tasks"].values()} | {AUX}):
        o = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=peak)
        s = tr._scheduler(o, WARMUP, STEPS)
        for i in range(STEPS):
            if s.last_epoch != i or o.param_groups[0]["lr"] != peak * rt.factor(i):
                raise ValueError(("schedule", peak, i))
            o.step()
            s.step()
    for group, entry in plan["bases"].items():
        folder, receipt = ch.sources.stage(group, "base")
        cfg = ch.run.load(folder / "config.json")
        with safe_open(folder / "model.safetensors", framework="pt", device="cpu") as f:
            count = sum(k.startswith("model.layers.") and len(f.get_slice(k).get_shape()) == 2 for k in f.keys())
        if receipt != entry["base"] or cfg["model_type"] != "llama" or count != 224 or 7 * cfg["num_hidden_layers"] != 224:
            raise ValueError("Incompatible weights or model configuration " + group)
        print("base", group, "hidden size", cfg["hidden_size"], "microbatch", entry["microbatch"], flush=True)
    tok = tr._load_tokenizer(folder)
    for block in BLOCKS:
        _, ids = encode(tr, tok, data, block)
        print("block", block, len(ids), "events, encodings as in the earlier runs", flush=True)
    dst = root / "plan.json"
    if dst.exists() and D(ch.run.load(dst)) != D(plan):
        raise ValueError("Incompatible existing plan")
    ch.run.save(dst, plan)
    print("verified", D(plan), len(plan["tasks"]), "tasks", flush=True)


def reached(history, level):
    """(node before, node) where the training probe first is at or under ``level``. None when it never is."""
    nodes = [(r["step"], r["monitor"]) for r in history if "monitor" in r]
    for j, (step, loss) in enumerate(nodes):
        if loss <= level:
            return (nodes[j - 1][0] if j else None, step)
    return None


def train(root, plan, key, path, device, meta, steps=STEPS, nodes=NODES, level=FIT, stop=None):
    """One pass of the main design. Leaves the weights of step ``steps`` and of the two nodes around ``level``.

    Resume points are written at nodes only, so the weights of the last node are always at hand. With
    ``stop`` the run ends after that node with a resume point, which the smoke uses to test the resume.
    """
    import torch
    tr = trainer()
    exp = meta["experiment"]
    arm, lr, entry = exp["arm"], exp["lr"], plan["bases"][exp["base"]]
    base, receipt = ch.sources.stage(exp["base"], "base")
    if receipt != entry["base"]:
        raise ValueError("Base checkpoint differs from the plan")

    def config(optimizer, rate, **extra):
        return tr.TrainConfig(base, Path("train.jsonl"), Path("dev_monitor.jsonl"), path, optimizer=optimizer, main_lr=rate,
                              aux_lr=AUX, steps=STEPS, schedule_total_steps=STEPS, microbatch_size=entry["microbatch"],
                              seed=SEED, matmul_precision="tf32", **extra)
    tr._seed_everything(SEED)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    tok = tr._load_tokenizer(base)
    encoded, ids = encode(tr, tok, root / "vt", exp["block"])
    probe = dict(monitor=probes.rows(root / "vt/probe_M.jsonl"))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = tr._load_model(base, device, "sdpa").train()
    main, aux, part = sp.optimizers(tr, model, config, arm, lr)
    hidden = list(main.param_groups[0]["params"])
    if (part["hidden_matrix_count"] != 224 or not part["unique_coverage_pass"] or len(main.param_groups) != 1
            or len(hidden) != 224 or main.param_groups[0]["lr"] != lr or aux.param_groups[0]["lr"] != AUX):
        raise ValueError("Optimizer does not hold the 224 hidden matrices at the registered rates")
    where = {id(p): n for n, p in model.named_parameters()}
    # Base weights, taken before any resume point is restored.
    start = [p.detach().clone() for p in hidden]
    scale = math.sqrt(sum(float(w.double().pow(2).sum()) for w in start))
    opts = (main, aux)
    sched = [tr._scheduler(o, WARMUP, STEPS) for o in opts]
    with ch.inference():
        reader, rtok = ch.run.load_model(base, device)
        reader.eval()
    identity, ck = D([meta["plan"], key, steps]), path / "resume.pt"

    def each():
        return [math.sqrt(float((p.detach() - w).double().pow(2).sum())) for p, w in zip(hidden, start)]

    def held():
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def write(name, state):
        tmp = path / (name + ".part")
        torch.save(state, tmp)
        os.replace(tmp, path / (name + ".pt"))

    history = sw.restore(ck, model, opts, sched, identity) if ck.exists() else []
    if history and (len(history) not in nodes or "monitor" not in history[-1]):
        raise ValueError("The resume point is not at a node")
    crossing = reached(history, level)
    previous = held() if history and crossing is None else None
    rt.check_rates(history, arm, lr)
    began = last = time.time()
    for i in range(len(history), steps):
        if any(s.last_epoch != i for s in sched):
            raise ValueError("Incorrect LR position after resume")
        v = ch.mixed.step_model(model, tr, opts, sched, encoded, ids[64 * i:64 * (i + 1)], pad, device,
                                micro=entry["microbatch"])
        if v["lr"] != lr * rt.factor(i) or v["aux_lr"] != AUX * rt.factor(i):
            raise ValueError(f"Bad learning rate at {i + 1}")
        row = dict(step=i + 1, arm=arm, **v)
        history.append(row)
        if i + 1 not in nodes:
            continue
        model.zero_grad(set_to_none=True)
        with ch.inference():
            reader.load_state_dict(model.state_dict(), strict=True)
            row["monitor"] = ch.ch_transfer.monitor(reader, rtok, probe)
        row["displacement"] = math.sqrt(sum(x * x for x in each()))
        if not math.isfinite(row["monitor"] + row["displacement"]):
            raise FloatingPointError("non-finite training probe or displacement")
        print("NODE", key, i + 1, row, flush=True)
        if crossing is None:
            crossing = reached(history, level)
            if crossing is None:
                previous = None
                previous = held()
            else:
                if crossing[0] is not None:
                    write("before", previous)
                if i + 1 < steps:
                    write("after", held())
                previous = None
        if i + 1 == stop or (i + 1 < steps and time.time() - last >= SAVE_SECONDS):
            ch.save_state(ck, model, opts, sched, history, identity)
            last = time.time()
        if i + 1 == stop:
            return None
    if steps == STEPS and sum(r["target_tokens"] for r in history) != ENCODED[BLOCKS[exp["block"]][0]][1]:
        raise ValueError("Wrong token exposure")
    by = each()
    states = {"final": steps}
    if crossing:
        states.update({n: s for n, s in zip(("before", "after"), crossing) if s is not None and s < steps})
    if any(n != "final" and not (path / (n + ".pt")).exists() for n in states):
        raise ValueError("The weights around the fit level are missing")
    return dict(displacement=dict(norm=history[-1]["displacement"], relative=history[-1]["displacement"] / scale,
                                  by_matrix={where[id(p)]: x for p, x in zip(hidden, by)}),
                curve=[[r["step"], r["monitor"], r["displacement"]] for r in history if "monitor" in r],
                crossing=list(crossing) if crossing else None, states=states, metrics=history,
                weights=sw.keep_weights(model, path / WEIGHTS), seconds=time.time() - began)


def weights_of(path, state):
    return path / (WEIGHTS if state == "final" else state + ".pt")


def diet(path, final):
    """Delete the large files of a run that are no longer needed."""
    for name in ("resume.pt", "before.pt", "after.pt", *((WEIGHTS,) if final else ())):
        (path / name).unlink(missing_ok=True)


def run_one(root, plan, key, exp, device, stamp):
    """The training of one run under ``key``. Returns its record, or None when its training failed."""
    path = root / "runs" / key
    path.mkdir(parents=True, exist_ok=True)
    done = path / "done.json"
    if done.exists():
        old = ch.run.load(done)
        if old["meta"]["plan"] != D(plan) or old["meta"]["experiment"] != exp:
            raise ValueError("A finished run differs from the one that is due: " + key)
        return old["result"]
    if (path / "diverged.json").exists():
        return None
    meta = dict(stamp, plan=D(plan), key=key, experiment=exp, start=time.time())
    print("START", key, exp["arm"], exp["lr"], meta["plan"], flush=True)
    try:
        result = train(root, plan, key, path, device, meta)
    except (ValueError, RuntimeError, FloatingPointError) as e:
        if not rt.diverged(e):
            raise
        # A rate at which the training itself fails is an outcome. It is recorded and not tried again.
        ch.run.save(path / "diverged.json", dict(meta=meta, end=time.time(), error=repr(e)))
        diet(path, True)
        print("DIVERGED", key, repr(e), flush=True)
        return None
    ch.run.save(done, dict(meta=meta, end=time.time(), result=result))
    (path / "resume.pt").unlink(missing_ok=True)
    print("TRAINED", key, "displacement", result["displacement"]["norm"], "seconds", round(result["seconds"]), flush=True)
    return result


def read_run(data, path, plan, key, exp, device, keep):
    """Generate the probes on every state of one run, one file per state, then delete what is not kept."""
    import torch
    if (path / "read.json").exists():
        return
    result = ch.run.load(path / "done.json")["result"]
    began, model = time.time(), None
    for state in STATES:
        dst = path / f"read_{state}.json.gz"
        if state not in result["states"]:
            continue
        receipt = D([D(plan), key, state, result["states"][state]])
        if dst.exists():
            if ch.run.load(dst)["receipt"] != receipt:
                raise ValueError("Mismatched completed readout " + key)
            continue
        with ch.inference():
            if model is None:
                folder, base = ch.sources.stage(exp["base"], "base")
                if base != plan["bases"][exp["base"]]["base"]:
                    raise ValueError("Base checkpoint differs from the plan")
                model, tok = ch.run.load_model(folder, device)
                model.eval()
            model.load_state_dict(torch.load(weights_of(path, state), map_location="cpu", weights_only=True), strict=True)
            panels = score.generation(model, tok, data, GENERATION_BATCH)
        ch.run.save(dst, dict(receipt=receipt, key=key, state=state, step=result["states"][state], panels=panels))
        print("READ", key, state, result["states"][state],
              {p: round(100 * sum(r["valid"] for r in rows) / len(rows), 2) for p, rows in panels.items()}, flush=True)
    del model
    ch.run.save(path / "read.json", dict(plan=D(plan), key=key, states=result["states"], seconds=time.time() - began))
    diet(path, not keep)


def search(root, plan, name, device, stamp, weights):
    """The runs of one matched task. Returns "ran" when it ended here, "waiting" when a run it needs is not there yet."""
    task = plan["tasks"][name]
    head = f"{task['base']}-{task['block']}"
    ref_key, record = f"{head}-{task['target']}", root / "tasks" / name / "match.json"
    target = None

    def close(accepted, history, reason):
        out = dict(task=name, reference=ref_key, target=target, accepted=accepted, reason=reason, history=history,
                   exponent=last_exponent([(h["rate"], h["displacement"]) for h in history]), plan=D(plan))
        if accepted is not None:
            h = history[accepted - 1]
            out.update(key=f"{name}-i{accepted}", rate=h["rate"], displacement=h["displacement"], ratio=h["ratio"])
        ch.run.save(record, out)
        print("MATCH", name, "accepted run", accepted, reason, [round(h["ratio"], 4) for h in history], flush=True)
        return "ran"
    ref = root / "runs" / ref_key
    if (ref / "diverged.json").exists():
        return close(None, [], "the training of the reference failed")
    if not (ref / "done.json").exists():
        return "waiting"
    pilot = None
    if task["block"] != plan["pilot"]:
        p = root / "tasks" / f"{task['base']}-{plan['pilot']}-{task['cell']}" / "match.json"
        if not p.exists():
            return "waiting"
        pilot = ch.run.load(p)
    target = ch.run.load(ref / "done.json")["result"]["displacement"]["norm"]
    first, history = task["first"], []
    rate = start_rate(first, pilot, target)
    for n in range(1, plan["max_runs"] + 1):
        key = f"{name}-i{n}"
        exp = dict({k: task[k] for k in TASK}, lr=rate, iteration=n)
        result = run_one(root, plan, key, exp, device, stamp)
        gc.collect()
        if result is None:
            return close(None, history, f"the training of run {n} failed")
        far = result["displacement"]["norm"]
        history.append(dict(iteration=n, rate=rate, displacement=far, ratio=far / target))
        if within(far, target, plan["tolerance"]):
            read_run(root / "vt", root / "runs" / key, plan, key, exp, device, weights and task["base"] in plan["kept"])
            return close(n, history, "within the tolerance")
        # A run that is not accepted is never read.
        diet(root / "runs" / key, True)
        rate = next_rate([(h["rate"], h["displacement"]) for h in history], target, first,
                         pilot.get("exponent") if pilot else None)
        if rate is None:
            return close(None, history, "the rule gives a rate that was already run")
    return close(None, history, "no run within the tolerance")


def advance(root, plan, name, device, stamp, weights):
    """Take one task as far as it can go. Returns "finished", "ran" or "waiting"."""
    task = plan["tasks"][name]
    if task["kind"] == "matched":
        return "finished" if (root / "tasks" / name / "match.json").exists() else search(root, plan, name, device, stamp, weights)
    path = root / "runs" / name
    if (path / "read.json").exists() or (path / "diverged.json").exists():
        return "finished"
    exp = dict({k: task[k] for k in TASK}, lr=task["lr"])
    if run_one(root, plan, name, exp, device, stamp) is not None:
        gc.collect()
        read_run(root / "vt", path, plan, name, exp, device, weights and task["base"] in plan["kept"])
    return "ran"


def order(plan, bases):
    """The tasks of the bases in the order given: references, the matched cells of the pilot block, then the others."""
    cells, blocks = [*REFERENCE, *MATCHED], list(BLOCKS)

    def priority(name):
        e = plan["tasks"][name]
        pilot = e["block"] != plan["pilot"]
        return (bases.index(e["base"]), e["kind"] == "matched", pilot, blocks.index(e["block"]), cells.index(e["cell"]))
    return sorted((n for n, e in plan["tasks"].items() if e["base"] in bases), key=priority)


def stamped():
    import torch
    import transformers
    return dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), transformers=transformers.__version__,
                worker=os.environ.get("GPUQ_JOB", "unknown"))


def worker(root, plan, bases, weights):
    """Run tasks until none is left. A task is taken from the first base in the list that has one ready."""
    import fcntl
    import torch
    checked(plan)
    names = order(plan, bases)
    device, stamp, idle = ch.run.setup(), stamped(), 0
    while True:
        ran, waiting, busy = False, [], 0
        for name in names:
            folder = root / "tasks" / name
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / "lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    busy += 1
                    continue
                state = advance(root, plan, name, device, stamp, weights)
            if state == "ran":
                ran = True
                break
            if state == "waiting":
                waiting.append(name)
        if ran:
            # Start again from the top: a task that was waiting may be ready now.
            idle = 0
            gc.collect()
            torch.cuda.empty_cache()
            continue
        # A waiting task needs a run that another worker holds. Look again later, and give up after three
        # looks in which no worker held anything.
        idle = 0 if busy else idle + 1
        if waiting and idle < 3:
            time.sleep(POLL_SECONDS)
            continue
        if waiting:
            print("STOPPED, no run in progress can supply what these tasks wait for:", waiting, flush=True)
        else:
            print("No remaining unlocked tasks", flush=True)
        return


def smoke(root, plan, bases):
    """Three updates of every hidden optimizer on every base, stopped and resumed after the second, and one full readout.

    Uses the code of the real runs. Writes under smoke/, never under runs/.
    """
    import torch
    checked(plan)
    device, stamp = ch.run.setup(), stamped()
    for base in bases:
        for cell in ("adamw_ref", "muon_ref", "p1_at_adamw"):
            task = plan["tasks"][f"{base}-{plan['pilot']}-{cell}"]
            key = f"{base}-{cell}"
            path = root / "smoke/runs" / key
            path.mkdir(parents=True, exist_ok=True)
            diet(path, True)
            for old in path.glob("*.json*"):
                old.unlink()
            exp = dict({k: task[k] for k in TASK}, lr=task.get("lr", task.get("first")))
            meta = dict(stamp, plan=D(plan), key=key, experiment=exp, start=time.time())
            # Every loss is under this level, so the first node is the crossing and its weights are written.
            args = dict(steps=3, nodes=(1, 2, 3), level=1e9)
            if train(root, plan, key, path, device, meta, stop=2, **args) is not None or not (path / "resume.pt").exists():
                raise ValueError("The stopped run left no resume point")
            result = train(root, plan, key, path, device, meta, **args)
            if (len(result["metrics"]) != 3 or len(result["curve"]) != 3 or result["states"] != {"final": 3, "after": 1}
                    or not 0 < result["displacement"]["norm"]):
                raise ValueError("Incomplete smoke run")
            ch.run.save(path / "done.json", dict(meta=meta, end=time.time(), result=result))
            if cell == "adamw_ref":
                read_run(root / "vt", path, plan, key, exp, device, False)
            diet(path, True)
            gc.collect()
            torch.cuda.empty_cache()
            print("SMOKE PASSED", key, "seconds", round(time.time() - meta["start"], 1), "curve", result["curve"],
                  "peak GiB", round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), flush=True)


def status(root, plan):
    """Progress from displacements and rates only. Prints no accuracy."""
    for base in plan["bases"]:
        mine = {n: e for n, e in plan["tasks"].items() if e["base"] == base}
        refs = [n for n, e in mine.items() if e["kind"] == "reference"]
        print(base, "table cells", sum((root / "runs" / n / "read.json").exists() for n in refs), "/", len(refs), "failed",
              sum((root / "runs" / n / "diverged.json").exists() for n in refs))
        for cell in MATCHED:
            names = [n for n, e in mine.items() if e["cell"] == cell]
            got = [ch.run.load(root / "tasks" / n / "match.json") for n in names if (root / "tasks" / n / "match.json").exists()]
            ok = [m for m in got if m["accepted"] is not None]
            print("  ", cell, "matched", len(ok), "/", len(names), "not matched", len(got) - len(ok), "runs",
                  sum(len(m["history"]) for m in got), "rates", [float(f"{m['rate']:.4g}") for m in ok],
                  "ratios", [round(m["ratio"], 4) for m in ok])
    left = [n for n, e in plan["tasks"].items() if not (root / "runs" / n / "diverged.json").exists() and not
            (root / ("tasks" if e["kind"] == "matched" else "runs") / n
             / ("match.json" if e["kind"] == "matched" else "read.json")).exists()]
    print("tasks finished", len(plan["tasks"]) - len(left), "/", len(plan["tasks"]), "runs", len(list(root.glob("runs/*/done.json"))),
          "kept weights", len(list(root.glob("runs/*/" + WEIGHTS))))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("prepare", "smoke", "worker", "status"))
    parser.add_argument("--bases", nargs="+", choices=tuple(BASES), default=list(BASES),
                        help="smoke, worker: the bases to use; a worker prefers them in the order given")
    parser.add_argument("--no-weights", action="store_true", help="keep no end point")
    args = parser.parse_args()
    if len(set(args.bases)) != len(args.bases):
        raise ValueError("A base is given twice")
    root = Path(os.environ["K"]).resolve()
    if args.action == "prepare":
        prepare(root)
        return
    plan = ch.run.load(root / "plan.json")
    if args.action == "smoke":
        smoke(root, plan, args.bases)
    elif args.action == "worker":
        worker(root, plan, args.bases, not args.no_weights)
    else:
        status(root, plan)


if __name__ == "__main__":
    main()
