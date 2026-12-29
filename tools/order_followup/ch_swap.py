"""Direction of one optimizer at the step length of the other, on the mirror data.

See FOLLOWUP_20261230.md, part D. Four hidden policies run all 682 steps on the single-cycle
schedule of part C: native AdamW, native Muon, AdamW's direction at Muon's per-matrix step length,
and Muon's direction at AdamW's. Both optimizer states see the same gradients in every run. Each
run is read at the seven steps of part C, logs both step lengths at every update, and keeps its
weights at step 682 and the spectrum of its hidden displacement.
"""
import argparse
import gc
import hashlib
import math
import os
from pathlib import Path
import shutil
import sys
import time

from . import ch_run as ch, ch_symmetric as sym, probes
from .ch_swap_optim import ARMS, Crossed

D = ch.D
HERE = Path(__file__).resolve().parent
VERSION = "ch-swap-v1"
STEPS, WARMUP, AUX = 682, 48, 3e-5
NODES = (155, 248, 341, 434, 527, 620, 682)
LABELS = tuple(f"step_{n}" for n in NODES)
SAVE_SECONDS = 600
RATE = {"a": ch.mixed.LR["adamw"], "m": ch.mixed.LR["muon"]}
SOURCE = {"a": "adamw", "m": "muon"}
# One order per rotation in each block, all four with frozen transfer panels. The core repeats
# the two orders of part C. The extension adds the other two orders of the 300M switch.
BLOCKS = {"core": (2026122801, 2026122802), "extra": (2026122803, 2026122804)}
WEIGHTS, SPECTRUM = "weights_682.pt", "spectrum_682.json.gz"


def factor(step):
    """The single-cycle factor of the frozen trainer, as in part C: 48 warmup steps, cosine to 0.1 at 682."""
    if step < WARMUP:
        return max(1e-12, float(step + 1) / max(1, WARMUP))
    progress = min(1.0, float(step - WARMUP) / max(1, STEPS - WARMUP))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def jobs():
    out = {}
    for block, orders in BLOCKS.items():
        for seed in orders:
            k = 2 * (ch.tt.SEEDS.index(seed) % 2)
            for m in (0, 1):
                for arm in ARMS:
                    out[f"k{k}-s{seed}-m{m}-{arm}"] = dict(rotation=k, seed=seed, mirror=m, arm=arm, block=block)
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
    if (len(todo) != 32 or len(stems) != 8 or set(stems) != set(inputs["transfer"])
            or any(sorted({e["rotation"] for e in todo.values() if e["block"] == b}) != [0, 2] for b in BLOCKS)):
        raise ValueError("Expected 32 runs over the four orders and two mirrors of the 300M switch")
    return dict(schema=1, experiment=VERSION, prior=sym.INPUT_PLAN, jobs=todo, nodes=list(NODES),
                panels=dict(grid=inputs["grid"], transfer={s: inputs["transfer"][s] for s in stems}),
                code={n: probes.sha(HERE / (n + ".py")) for n in ("ch_swap", "ch_swap_optim")},
                factor=[factor(i) for i in range(STEPS)], rates={SOURCE[k]: v for k, v in RATE.items()},
                aux_lr=AUX, warmup=WARMUP, steps=STEPS,
                arms={a: dict(direction=SOURCE[d], length=SOURCE[n]) for a, (d, n) in ARMS.items()},
                evaluation="steps 155..620: pair grid 2048 + transfer 512 + training M 256; step 682: full grid",
                policy="every step both native optimizers move the 224 hidden matrices from the same weights; a matrix "
                       "takes the direction of one movement at the Frobenius length of the other; aux AdamW 3e-5",
                endpoint="step 682, Rebind: Muon minus AdamW split into the main effect of the direction and "
                         "the main effect of the length")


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
    for peak in (*RATE.values(), AUX):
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


def check_rates(metrics, arm):
    rate = RATE[ARMS[arm][1]]
    for i, row in enumerate(metrics):
        if (row["step"] != i + 1 or row["arm"] != arm or row["lr"] != rate * factor(i)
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


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def keep_weights(model, dest):
    """The whole model at the end of the run, loadable with load_state_dict. Returns its receipt."""
    import torch
    tmp = dest.with_suffix(".part")
    try:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, tmp)
        os.replace(tmp, dest)
    finally:
        # A failed write must not leave a partial file on a full disk.
        tmp.unlink(missing_ok=True)
    return dict(file=dest.name, sha256=file_sha(dest), bytes=dest.stat().st_size)


def spectrum(names, hidden, start):
    """Shape of the displacement of every hidden matrix: its norms and two effective ranks.

    The singular values are the roots of the eigenvalues of the smaller Gram matrix in double
    precision. That resolves them down to about 1e-8 of the largest, and smaller ones do not
    matter to these summaries. It costs seconds for the whole model.
    """
    import torch
    rows = []
    with torch.no_grad():
        for name, p, w in zip(names, hidden, start, strict=True):
            x = (p.detach() - w).double()
            s = torch.linalg.eigvalsh(x @ x.T if x.shape[0] <= x.shape[1] else x.T @ x).clamp_min(0).sqrt()
            fro, top, total = float(x.norm()), float(s.max()), float(s.sum())
            share = s[s > 0] / total if total > 0 else s[:0]
            rows.append(dict(name=name, shape=list(p.shape), fro=fro, top=top,
                             stable_rank=(fro / top) ** 2 if top > 0 else 0.,
                             entropy_rank=float(torch.exp(-(share * share.log()).sum())) if total > 0 else 0.))
    if not all(math.isfinite(r[k]) for r in rows for k in ("fro", "top", "stable_rank", "entropy_rank")):
        raise FloatingPointError("Nonfinite singular values")
    return rows


def train(q, t, c, training, plan, key, path, device, meta, smoke=False, keep=True):
    import torch
    sys.path.insert(0, str(probes.VT))
    import train_surface as tr
    if Path(tr.__file__).resolve() != (probes.VT / "train_surface.py").resolve():
        raise ValueError("Unregistered trainer")
    exp = meta["experiment"]
    arm, mirror = exp["arm"], exp["mirror"]
    rate = RATE[ARMS[arm][1]]
    rows, ids = ch.curriculum(q, training, exp)
    grid = ch.get_panel(c, plan["panels"], "grid")
    panel = ch.get_panel(c, plan["panels"], "transfer", stem(exp))
    base, receipt = ch.sources.stage(ch.mixed.GROUP, "base")
    if receipt != training["base"]:
        raise ValueError("Base checkpoint mismatch")

    def config(optimizer):
        return tr.TrainConfig(base, Path("train.jsonl"), Path("dev_monitor.jsonl"), path,
                              optimizer=optimizer, main_lr=ch.mixed.LR[optimizer], aux_lr=AUX, steps=STEPS,
                              schedule_total_steps=STEPS, microbatch_size=16, seed=20261022,
                              matmul_precision="tf32")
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
    a, aux, pa = tr._optimizers(model, config("adamw"))
    m, _, pm = tr._optimizers(model, config("muon"))
    if any(p["hidden_matrix_count"] != 224 or not p["unique_coverage_pass"] for p in (pa, pm)):
        raise ValueError("Parameter partition mismatch")
    engine = Crossed(a, m, arm)
    hidden = engine.ps
    if (len(hidden) != 224 or a.param_groups[0]["lr"] != RATE["a"] or m.param_groups[0]["lr"] != RATE["m"]
            or aux.param_groups[0]["lr"] != AUX):
        raise ValueError("Optimizers do not hold the 224 hidden matrices at the registered rates")
    where = {id(p): n for n, p in model.named_parameters()}
    names = [where[id(p)] for p in hidden]
    # Base weights, taken before any snapshot is restored.
    start = [p.detach().clone() for p in hidden]
    scale = math.sqrt(sum(float(w.double().pow(2).sum()) for w in start))
    opts = (a, m, aux)
    sched = [tr._scheduler(o, WARMUP, STEPS) for o in opts]
    with ch.inference():
        reader, rtok = ch.run.load_model(base, device)
        reader.eval()
    identity = D([meta["plan"], key, smoke])
    ck = path / "resume.pt"

    def update(i):
        v = ch.mixed.step_model(model, tr, (engine, aux), sched, encoded, ids[64 * i:64 * (i + 1)], pad, device, micro=16)
        if (v["lr"] != rate * factor(i) or v["aux_lr"] != AUX * factor(i)
                or int(a.state[hidden[0]]["step"]) != i + 1 or int(m.state[hidden[0]]["step"]) != i + 1):
            raise ValueError(f"Bad learning rate or optimizer state at {i + 1}")
        return dict(step=i + 1, arm=arm, **v, audit=dict(engine.last))

    def distance():
        each = [float((p.detach() - w).double().pow(2).sum()) for p, w in zip(hidden, start)]
        moved = math.sqrt(sum(each))
        return dict(norm=moved, relative=moved / scale, by_matrix=[math.sqrt(x) for x in each])

    if smoke:
        # Two real updates, a snapshot round trip across a third, then every evaluator on a few rows.
        log = [update(0), update(1)]
        print("SMOKE STEPS", key, log, flush=True)
        ch.save_state(ck, model, opts, sched, log, identity)
        kept = [p.detach().clone() for p in hidden]
        update(2)
        if restore(ck, model, opts, sched, identity) != log or any(not torch.equal(p, w) for p, w in zip(hidden, kept)):
            raise ValueError("Snapshot did not restore the weights")
        log.append(update(2))
        check_rates(log, arm)
        ck.unlink()
        moved = distance()
        small = dict(grid, rows=grid["rows"][:16])
        with ch.inference():
            reader.load_state_dict(model.state_dict(), strict=True)
            loss = ch.ch_transfer.monitor(reader, rtok, dict(panel, monitor=panel["monitor"][:8]))
            few = ch.ch_transfer.evaluate(reader, rtok, dict(panel, transfer=panel["transfer"][:8]), batch=ch.BATCH)
            pairs = ch.ch_grid.evaluate(reader, rtok, small, mirror, batch=ch.BATCH)
            full = ch.ch_grid.evaluate(reader, rtok, small, mirror, batch=ch.BATCH, decode=True)
        shape = spectrum(names[:4], hidden[:4], start[:4])
        receipt = keep_weights(model, path / WEIGHTS)
        loaded = torch.load(path / WEIGHTS, map_location="cpu", weights_only=True)
        same = all(torch.equal(loaded[n], p.detach().cpu()) for n, p in model.named_parameters())
        (path / WEIGHTS).unlink()
        if (len(few["predictions"]) != 8 or len(pairs["rows"]) != 16 or len(full["rows"]) != 16 or not same
                or not math.isfinite(loss) or not 0 < moved["norm"] < scale or len(moved["by_matrix"]) != 224
                or any(not math.isclose(pairs["pooled"][k], full["pooled"][k], rel_tol=1e-3, abs_tol=5e-3)
                       for k in ("C", "H", "neutral_C", "neutral_H"))):
            raise ValueError("Smoke readout is incomplete or the two grid modes disagree")
        return dict(smoke=True, steps=log, monitor=loss, displacement={k: moved[k] for k in ("norm", "relative")},
                    transfer=few["macro"], grid=pairs["pooled"], spectrum=shape, weights_bytes=receipt["bytes"])

    def advance(history, end):
        check_rates(history, arm)
        last = time.time()
        for i in range(len(history), end):
            if any(s.last_epoch != i for s in sched):
                raise ValueError("Incorrect LR position after resume")
            history.append(update(i))
            if i % 25 == 0 or i + 1 == end:
                print("STEP", key, i + 1, history[-1], flush=True)
                ch.run.save(path / "trajectory.json", history)
            if i + 1 == end or time.time() - last >= SAVE_SECONDS:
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
        moved = distance()
        with ch.inference():
            reader.load_state_dict(model.state_dict(), strict=True)
            loss = ch.ch_transfer.monitor(reader, rtok, panel)
            transfer = ch.ch_transfer.evaluate(reader, rtok, panel, batch=ch.BATCH)
            if not full:
                out = ch.ch_grid.evaluate(reader, rtok, grid, mirror, batch=ch.BATCH)
                gridout = {k: out[k] for k in ("sha256", "rows", "pooled", "by_family")}
        if full:
            gridout = ch.readout(path, label, reader, rtok, grid, mirror, stamp)
        if (len(transfer["predictions"]) != 512 or len(gridout["rows"]) != 2048
                or not math.isfinite(loss + moved["norm"])):
            raise ValueError("Incomplete readout")
        packet = dict(identity=identity, label=label, receipt=stamp, meta=meta, step=len(history), full=full,
                      metrics=history, monitor=loss, displacement=moved, grid=gridout, transfer=transfer)
        ch.run.save(dest, packet)
        print("EVALUATED", key, label, "train_M", loss, "displacement", moved["norm"], flush=True)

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
        check_rates(report["metrics"], arm)
        results[label] = dict(step=node, monitor=report["monitor"],
                              displacement={k: report["displacement"][k] for k in ("norm", "relative")},
                              pooled=report["grid"]["pooled"], by_family=report["grid"]["by_family"],
                              transfer=report["transfer"]["macro"])
    # The model now holds step 682, trained here or restored from the snapshot of that step. Its
    # distance from the base must be the one of the last readout.
    final = ch.run.load(path / (LABELS[-1] + ".json.gz"))["displacement"]["norm"]
    if not math.isclose(distance()["norm"], final, rel_tol=1e-6):
        raise ValueError("The model in memory is not the one of the last readout")
    # Two descriptive extras. Neither may cost a finished run its readouts.
    try:
        shape = dict(identity=identity, step=STEPS, rows=spectrum(names, hidden, start))
    except Exception as e:  # noqa: BLE001
        shape = dict(identity=identity, step=STEPS, error=repr(e))
        print("SPECTRUM NOT COMPUTED", key, repr(e), flush=True)
    ch.run.save(path / SPECTRUM, shape)
    results["spectrum"] = "error" not in shape
    if keep:
        try:
            results["weights"] = keep_weights(model, path / WEIGHTS)
        except (OSError, RuntimeError) as e:  # PyTorch reports a full disk as a RuntimeError
            results["weights"] = dict(error=repr(e))
            print("WEIGHTS NOT KEPT", key, repr(e), flush=True)
    else:
        results["weights"] = None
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
              result["displacement"], result["steps"][-1]["audit"], flush=True)
        gc.collect()
        torch.cuda.empty_cache()


def worker(q, t, c, plan, blocks, keep):
    import fcntl
    import torch
    import transformers
    training = ch.tt.checked(t)
    if D(plan) != D(build_plan(c, t)):
        raise ValueError("Queue protocol mismatch")
    device = ch.run.setup()
    gpu = torch.cuda.get_device_name(0)
    orders = [s for b in BLOCKS.values() for s in b]

    def priority(key):
        e = plan["jobs"][key]
        # Finish started runs, then the core block. The four arms of one order and mirror stay together.
        started = (c / "runs" / key / "running.json").exists()
        return (not started, list(BLOCKS).index(e["block"]), orders.index(e["seed"]), e["mirror"],
                list(ARMS).index(e["arm"]))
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
            result = train(q, t, c, training, plan, key, path, device, meta, keep=keep)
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
    parser.add_argument("--no-weights", action="store_true", help="do not keep the weights of step 682")
    args = parser.parse_args()
    q, t, c = (Path(os.environ[n]).resolve() for n in ("Q", "T", "W"))
    if args.action == "prepare":
        prepare(q, t, c, Path(os.environ["S"]).resolve())
        return
    plan = ch.run.load(c / "plan.json")
    if args.action == "smoke":
        smoke(q, t, c, plan)
    elif args.action == "worker":
        worker(q, t, c, plan, args.blocks, not args.no_weights)
    else:
        for block in BLOCKS:
            keys = [k for k, e in plan["jobs"].items() if e["block"] == block]
            print(block, "complete", sum((c / "runs" / k / "done.json").exists() for k in keys), "/", len(keys),
                  "readouts", sum((c / "runs" / k / (label + ".json.gz")).exists() for k in keys for label in LABELS),
                  "/", len(keys) * len(LABELS), "weights", sum((c / "runs" / k / WEIGHTS).exists() for k in keys),
                  "spectra", sum((c / "runs" / k / SPECTRUM).exists() for k in keys))


if __name__ == "__main__":
    main()
