"""Spectral exponent by step size on the mirror data, read on the fixed-prefix grid.

See FOLLOWUP_20261229.md, part C. One hidden optimizer per run for all 682 steps on the original
single-cycle schedule. The arms are AdamW, Muon with its five Newton-Schulz iterations, and the
exact-SVD family U diag((s / s_max)^p) V^T of the frozen trainer at p = 0, 0.25, 0.5 and 1, all on
Muon's Nesterov input and at the Frobenius norm of Muon's step. Every run is read at seven steps
so that arms can be compared at equal training loss, and its hidden displacement from the base is
stored so that they can be compared at equal displacement.
"""
import argparse
import gc
import math
import os
from pathlib import Path
import shutil
import sys
import time

from . import ch_run as ch, ch_symmetric as sym, probes

D = ch.D
HERE = Path(__file__).resolve().parent
VERSION = "ch-spectral-v1"
STEPS, WARMUP, AUX = 682, 48, 3e-5
NODES = (155, 248, 341, 434, 527, 620, 682)
LABELS = tuple(f"step_{n}" for n in NODES)
SAVE_SECONDS = 600
# One order per rotation, both already carrying frozen transfer panels.
ORDERS = (2026122801, 2026122802)
TAG = {1e-4: "1e-4", 3e-4: "3e-4", 5e-4: "5e-4", 1e-3: "1e-3"}
RATES = (3e-4, 5e-4, 1e-3)
POWER = {"p0": 0.0, "p025": 0.25, "p05": 0.5, "p1": 1.0}
# The core answers the registered question. The extension adds the exact p = 0 bridge to Muon's
# Newton-Schulz step and a point between 0 and 0.5.
BLOCKS = {"core": {"adamw": (1e-4,), "muon": RATES, "p1": RATES, "p05": RATES},
          "extra": {"p0": (5e-4,), "p025": RATES}}
ARMS = tuple(a for arms in BLOCKS.values() for a in arms)


def factor(step):
    """The single-cycle factor of the frozen trainer: 48 warmup steps, cosine to 0.1 at 682."""
    if step < WARMUP:
        return max(1e-12, float(step + 1) / max(1, WARMUP))
    progress = min(1.0, float(step - WARMUP) / max(1, STEPS - WARMUP))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def jobs():
    out = {}
    for seed in ORDERS:
        k = 2 * (ch.tt.SEEDS.index(seed) % 2)
        for block, arms in BLOCKS.items():
            for arm, rates in arms.items():
                for lr in rates:
                    for m in (0, 1):
                        out[f"k{k}-s{seed}-m{m}-{arm}-lr{TAG[lr]}"] = dict(
                            rotation=k, seed=seed, mirror=m, arm=arm, lr=lr, block=block)
    return out


def stem(exp):
    return f"k{exp['rotation']}-s{exp['seed']}-m{exp['mirror']}"


def build_plan(c, t):
    inputs = ch.run.load(c / "input_plan.json")
    training = ch.tt.checked(t)
    if D(inputs) != sym.INPUT_PLAN or D(inputs["spec"]) != D(ch.specification(training)):
        raise ValueError("Frozen 300M recipe or instrumentation changed")
    todo = jobs()
    stems = sorted({stem(e) for e in todo.values()})
    if len(todo) != 56 or len(stems) != 4 or sorted({e["rotation"] for e in todo.values()}) != [0, 2]:
        raise ValueError("Expected 56 runs over two orders and two mirrors")
    return dict(schema=1, experiment=VERSION, prior=sym.INPUT_PLAN, jobs=todo, nodes=list(NODES),
                panels=dict(grid=inputs["grid"], transfer={s: inputs["transfer"][s] for s in stems}),
                code={n: probes.sha(HERE / (n + ".py")) for n in ("ch_spectral", "ch_spectral_optim")},
                factor=[factor(i) for i in range(STEPS)], aux_lr=AUX, warmup=WARMUP, steps=STEPS,
                evaluation="steps 155..620: pair grid 2048 + transfer 512 + training M 256; step 682: full grid",
                arms="adamw = AdamW; muon = MuonLM, five Newton-Schulz iterations; p0, p025, p05 = SpectralMuon "
                     "of the frozen trainer; p1 = the same update without a decomposition; aux AdamW 3e-5",
                endpoint="neutral C and Rebind at the hidden displacement of AdamW 1e-4, p1 minus muon; "
                         "and their slope on log displacement within each arm")


def prepare(q, t, c, source):
    """Copy the frozen grid and panels and register the plan. Needs PyTorch, not a GPU."""
    import torch
    sys.path.insert(0, str(probes.VT))
    import train_surface as tr
    c.mkdir(parents=True, exist_ok=True)
    for name in ("input_plan.json", "grid.json.gz"):
        if not (c / name).exists():
            shutil.copyfile(source / name, c / name)
    plan = build_plan(c, t)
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
    for exp in plan["jobs"].values():
        if exp["mirror"] == 0 and exp["arm"] == "adamw":
            _, ids = ch.curriculum(q, training, exp)
            print("order", exp["seed"], "rotation", exp["rotation"], len(ids), "events", flush=True)
    # The recorded rates must equal the trainer's own scheduler at every step and peak.
    for peak in (*TAG, AUX):
        o = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=peak)
        s = tr._scheduler(o, WARMUP, STEPS)
        for i in range(STEPS):
            if s.last_epoch != i or o.param_groups[0]["lr"] != peak * factor(i):
                raise ValueError(("schedule", peak, i))
            o.step()
            s.step()
    dst = c / "plan.json"
    if dst.exists() and D(ch.run.load(dst)) != D(plan):
        raise ValueError("Incompatible existing plan")
    ch.run.save(dst, plan)
    blocks = {b: sum(e["block"] == b for e in plan["jobs"].values()) for b in BLOCKS}
    print("verified", D(plan), blocks, "runs,", len(NODES), "readouts each", flush=True)


def optimizers(tr, model, config, arm, lr):
    """Hidden optimizer of one arm, the common auxiliary AdamW and the parameter partition."""
    if arm in ("adamw", "muon"):
        return tr._optimizers(model, config(arm, lr))
    if arm == "p1":
        from .ch_spectral_optim import Unrotated
        muon, aux, part = tr._optimizers(model, config("muon", lr))
        return Unrotated(muon.param_groups[0]["params"], lr=lr), aux, part
    return tr._optimizers(model, config("spectral", lr, spectral_power=POWER[arm]))


def check_rates(metrics, arm, lr):
    for i, row in enumerate(metrics):
        if (row["step"] != i + 1 or row["arm"] != arm or row["lr"] != lr * factor(i)
                or row["aux_lr"] != AUX * factor(i)):
            raise ValueError(f"Invalid policy or learning rate at update {i + 1}")


def restore(dest, model, opts, sched, identity):
    """ch_run.restore for any step count. This run saves between the readout steps too."""
    import torch
    obj = torch.load(dest, map_location="cpu", weights_only=True)
    if obj["identity"] != identity or not 0 < len(obj["metrics"]) <= STEPS:
        raise ValueError("Incorrect training snapshot")
    model.load_state_dict(obj["model"], strict=True)
    for o, x in zip(opts, obj["opts"], strict=True):
        o.load_state_dict(x)
    for s, x in zip(sched, obj["sched"], strict=True):
        s.load_state_dict(x)
        if s.last_epoch != len(obj["metrics"]):
            raise ValueError("Schedule mismatch")
    torch.set_rng_state(obj["cpu"])
    torch.cuda.set_rng_state(obj["cuda"], device=0)
    return obj["metrics"]


def train(q, t, c, training, plan, key, path, device, meta, smoke=False):
    import torch
    sys.path.insert(0, str(probes.VT))
    import train_surface as tr
    if Path(tr.__file__).resolve() != (probes.VT / "train_surface.py").resolve():
        raise ValueError("Unregistered trainer")
    exp = meta["experiment"]
    arm, lr, mirror = exp["arm"], exp["lr"], exp["mirror"]
    rows, ids = ch.curriculum(q, training, exp)
    grid = ch.get_panel(c, plan["panels"], "grid")
    panel = ch.get_panel(c, plan["panels"], "transfer", stem(exp))
    base, receipt = ch.sources.stage(ch.mixed.GROUP, "base")
    if receipt != training["base"]:
        raise ValueError("Base checkpoint mismatch")

    def config(optimizer, rate, **extra):
        return tr.TrainConfig(base, Path("train.jsonl"), Path("dev_monitor.jsonl"), path,
                              optimizer=optimizer, main_lr=rate, aux_lr=AUX, steps=STEPS,
                              schedule_total_steps=STEPS, microbatch_size=16, seed=20261022,
                              matmul_precision="tf32", **extra)
    tr._seed_everything(20261022)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    tok = tr._load_tokenizer(base)
    encoded = {}
    for rid in sorted(set(ids)):
        row = tr.encode_example(rows[rid], tok, max_context=2048, max_prompt_tokens=1024, max_target_tokens=768)
        encoded[rid] = {k: row[k] for k in ("input_ids", "labels")}
    # The encodings and the token count do not depend on the optimizer of the reference run.
    ref = ch.run.load(q / f"mixed/mixed/runs/k{exp['rotation']}-o22-m{mirror}-adamw/trained.json")
    if len(ids) != 43648 or D(encoded) != ref["encoding_sha256"]:
        raise ValueError("Training events or token encodings differ")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = tr._load_model(base, device, "sdpa").train()
    main, aux, part = optimizers(tr, model, config, arm, lr)
    if part["hidden_matrix_count"] != 224 or not part["unique_coverage_pass"] or len(main.param_groups) != 1:
        raise ValueError("Parameter partition mismatch")
    hidden = list(main.param_groups[0]["params"])
    if len(hidden) != 224 or main.param_groups[0]["lr"] != lr or aux.param_groups[0]["lr"] != AUX:
        raise ValueError("Optimizer does not hold the 224 hidden matrices at the registered rates")
    # Base weights, taken before any snapshot is restored.
    start = [p.detach().clone() for p in hidden]
    scale = math.sqrt(sum(float(w.double().pow(2).sum()) for w in start))
    opts = (main, aux)
    sched = [tr._scheduler(o, WARMUP, STEPS) for o in opts]
    with ch.inference():
        reader, rtok = ch.run.load_model(base, device)
        reader.eval()
    identity = D([meta["plan"], key, smoke])
    ck = path / "resume.pt"

    if smoke:
        # Two real updates, a snapshot round trip across a third, then every evaluator on a few rows.
        log = []

        def update(i):
            v = ch.mixed.step_model(model, tr, opts, sched, encoded, ids[64 * i:64 * (i + 1)], pad, device, micro=16)
            if v["lr"] != lr * factor(i) or v["aux_lr"] != AUX * factor(i):
                raise ValueError(f"Bad LR at {i + 1}")
            print("SMOKE STEP", key, i + 1, v, flush=True)
            return dict(step=i + 1, arm=arm, **v)
        log += [update(0), update(1)]
        ch.save_state(ck, model, opts, sched, log, identity)
        kept = [p.detach().clone() for p in hidden]
        update(2)
        if restore(ck, model, opts, sched, identity) != log or any(not torch.equal(p, w) for p, w in zip(hidden, kept)):
            raise ValueError("Snapshot did not restore the weights")
        check_rates(log + [update(2)], arm, lr)
        ck.unlink()
        moved = math.sqrt(sum(float((p.detach() - w).double().pow(2).sum()) for p, w in zip(hidden, start)))
        small = dict(grid, rows=grid["rows"][:16])
        with ch.inference():
            reader.load_state_dict(model.state_dict(), strict=True)
            loss = ch.ch_transfer.monitor(reader, rtok, dict(panel, monitor=panel["monitor"][:8]))
            few = ch.ch_transfer.evaluate(reader, rtok, dict(panel, transfer=panel["transfer"][:8]), batch=ch.BATCH)
            pairs = ch.ch_grid.evaluate(reader, rtok, small, mirror, batch=ch.BATCH)
            full = ch.ch_grid.evaluate(reader, rtok, small, mirror, batch=ch.BATCH, decode=True)
        if (len(few["predictions"]) != 8 or len(pairs["rows"]) != 16 or len(full["rows"]) != 16
                or not math.isfinite(loss) or not 0 < moved < scale
                or any(not math.isclose(pairs["pooled"][k], full["pooled"][k], rel_tol=1e-3, abs_tol=5e-3)
                       for k in ("C", "H", "neutral_C", "neutral_H"))):
            raise ValueError("Smoke readout is incomplete or the two grid modes disagree")
        return dict(smoke=True, steps=log, monitor=loss, displacement=dict(norm=moved, relative=moved / scale),
                    transfer=few["macro"], grid=pairs["pooled"])

    def advance(history, end):
        check_rates(history, arm, lr)
        last = time.time()
        for i in range(len(history), end):
            if any(s.last_epoch != i for s in sched):
                raise ValueError("Incorrect LR position after resume")
            v = ch.mixed.step_model(model, tr, opts, sched, encoded, ids[64 * i:64 * (i + 1)], pad, device, micro=16)
            if v["lr"] != lr * factor(i) or v["aux_lr"] != AUX * factor(i):
                raise ValueError(f"Bad LR at {i + 1}")
            history.append(dict(step=i + 1, arm=arm, **v))
            if i % 25 == 0 or i + 1 == end:
                print("STEP", key, i + 1, v, flush=True)
                ch.run.save(path / "trajectory.json", history)
            if i + 1 == end or time.time() - last >= SAVE_SECONDS:
                if int(main.state[hidden[0]]["step"]) != i + 1:
                    raise ValueError("Discontinuous optimizer state")
                ch.save_state(ck, model, opts, sched, history, identity)
                last = time.time()
        if len(history) != end or (end == STEPS and sum(r["target_tokens"] for r in history) != ref["target_tokens"]):
            raise ValueError("Wrong token exposure or endpoint")

    def endpoint(label, history):
        stamp = D([identity, label, history])
        dest = path / (label + ".json.gz")
        if dest.exists():
            if ch.run.load(dest)["receipt"] != stamp:
                raise ValueError("Mismatched completed readout")
            return
        full = len(history) == STEPS
        print("EVAL", key, label, "full" if full else "pairs", flush=True)
        model.zero_grad(set_to_none=True)
        moved = math.sqrt(sum(float((p.detach() - w).double().pow(2).sum()) for p, w in zip(hidden, start)))
        with ch.inference():
            reader.load_state_dict(model.state_dict(), strict=True)
            loss = ch.ch_transfer.monitor(reader, rtok, panel)
            transfer = ch.ch_transfer.evaluate(reader, rtok, panel, batch=ch.BATCH)
            if not full:
                out = ch.ch_grid.evaluate(reader, rtok, grid, mirror, batch=ch.BATCH)
                gridout = {k: out[k] for k in ("sha256", "rows", "pooled", "by_family")}
        if full:
            gridout = ch.readout(path, label, reader, rtok, grid, mirror, stamp)
        if len(transfer["predictions"]) != 512 or len(gridout["rows"]) != 2048 or not math.isfinite(loss + moved):
            raise ValueError("Incomplete readout")
        packet = dict(identity=identity, label=label, receipt=stamp, meta=meta, step=len(history), full=full,
                      metrics=history, monitor=loss, displacement=dict(norm=moved, relative=moved / scale),
                      grid=gridout, transfer=transfer)
        ch.run.save(dest, packet)
        print("EVALUATED", key, label, "train_M", loss, "displacement", moved, flush=True)

    history = restore(ck, model, opts, sched, identity) if ck.exists() else []
    for node, label in zip(NODES, LABELS, strict=True):
        if len(history) < node:
            advance(history, node)
        if len(history) == node:
            endpoint(label, history)
        elif not (path / (label + ".json.gz")).exists():
            raise ValueError("No readout at a step before the resume point")
    results = {}
    for node, label in zip(NODES, LABELS, strict=True):
        report = ch.run.load(path / (label + ".json.gz"))
        if (report["identity"] != identity or report["metrics"] != history[:node] or report["step"] != node
                or report["receipt"] != D([identity, label, report["metrics"]])):
            raise ValueError("Readout is not on this run")
        check_rates(report["metrics"], arm, lr)
        results[label] = dict(step=node, monitor=report["monitor"], displacement=report["displacement"],
                              pooled=report["grid"]["pooled"], by_family=report["grid"]["by_family"],
                              transfer=report["transfer"]["macro"])
    return results


def smoke(q, t, c, plan):
    """A few real updates and readouts of one run per arm. Writes under smoke/, never under runs/."""
    import torch
    import transformers
    training = ch.tt.checked(t)
    if D(plan) != D(build_plan(c, t)):
        raise ValueError("Queue protocol mismatch")
    device = ch.run.setup()
    for arm in ARMS:
        key = next(k for k, e in sorted(plan["jobs"].items()) if e["arm"] == arm)
        path = c / "smoke" / key
        path.mkdir(parents=True, exist_ok=True)
        meta = dict(plan=D(plan), key=key, experiment=plan["jobs"][key], gpu=torch.cuda.get_device_name(0),
                    start=time.time(), torch=str(torch.__version__), transformers=transformers.__version__)
        result = train(q, t, c, training, plan, key, path, device, meta, smoke=True)
        ch.run.save(path / "smoke.json", dict(meta=meta, end=time.time(), result=result))
        print("SMOKE PASSED", key, "seconds", round(time.time() - meta["start"], 1), "train_M", result["monitor"],
              result["displacement"], flush=True)
        gc.collect()
        torch.cuda.empty_cache()


def worker(q, t, c, plan, blocks):
    import fcntl
    import torch
    import transformers
    training = ch.tt.checked(t)
    if D(plan) != D(build_plan(c, t)):
        raise ValueError("Queue protocol mismatch")
    device = ch.run.setup()
    gpu = torch.cuda.get_device_name(0)

    def priority(key):
        e = plan["jobs"][key]
        p = ORDERS.index(e["seed"])
        # Finish started runs, then the core block. Keep one order on one GPU family where possible.
        started = (c / "runs" / key / "running.json").exists()
        return (not started, list(BLOCKS).index(e["block"]), int((p == 1) != ("H200" in gpu)), p,
                ARMS.index(e["arm"]), e["lr"], e["mirror"])
    for key in sorted((k for k, e in plan["jobs"].items() if e["block"] in blocks), key=priority):
        path = c / "runs" / key
        path.mkdir(parents=True, exist_ok=True)
        with (path / "lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            done = path / "done.json"
            if done.exists():
                if ch.run.load(done)["meta"]["plan"] != D(plan):
                    raise ValueError("Invalid run receipt")
                continue
            meta = dict(plan=D(plan), key=key, experiment=plan["jobs"][key], gpu=gpu, start=time.time(),
                        torch=str(torch.__version__), transformers=transformers.__version__,
                        worker=os.environ.get("GPUQ_JOB", "unknown"))
            print("START", key, gpu, meta["plan"], flush=True)
            ch.run.save(path / "running.json", meta)
            result = train(q, t, c, training, plan, key, path, device, meta)
            ch.run.save(done, dict(meta=meta, end=time.time(), result=result))
            (path / "resume.pt").unlink(missing_ok=True)
            print("DONE", key, flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    print("No remaining unlocked tasks")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("prepare", "smoke", "worker", "status"))
    parser.add_argument("--blocks", nargs="+", choices=tuple(BLOCKS), default=["core"])
    args = parser.parse_args()
    q, t, c = (Path(os.environ[n]).resolve() for n in ("Q", "T", "P"))
    if args.action == "prepare":
        prepare(q, t, c, Path(os.environ["S"]).resolve())
        return
    plan = ch.run.load(c / "plan.json")
    if args.action == "smoke":
        smoke(q, t, c, plan)
    elif args.action == "worker":
        worker(q, t, c, plan, args.blocks)
    else:
        for block in BLOCKS:
            keys = [k for k, e in plan["jobs"].items() if e["block"] == block]
            print(block, "complete", sum((c / "runs" / k / "done.json").exists() for k in keys), "/", len(keys),
                  "readouts", sum((c / "runs" / k / (label + ".json.gz")).exists() for k in keys for label in LABELS),
                  "/", len(keys) * len(LABELS))


if __name__ == "__main__":
    main()
