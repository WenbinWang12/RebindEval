"""Second-half data switch at the 341-step optimizer fork. See FOLLOWUP_20261229.md, part B.

Sixteen prefixes (four new training orders x two mirrors x AdamW or Muon) each fork at step 341
into four suffixes: AdamW or Muon, on the original events ("orig") or on the same events with
the names of eight treated families redrawn for every event ("div"). The other eight families
keep their mirror maps, so their Rebind probes stay outside the training assignments.

The optimizer side is ch_symmetric unchanged: two shadow histories, the 341-step rate cycle
repeated, the same checkpoints. Only the text of the treated second-half events differs.
"""
import argparse
import gc
import math
import os
from collections import Counter
from pathlib import Path
import shutil
import sys
import time

from . import ch_run as ch, ch_symmetric as sym, mixed_data, order, probes

D = ch.D
HERE = Path(__file__).resolve().parent
VERSION = "ch-dataswitch-v1"
ARMS = sym.ARMS
HALF = sym.HALF
DATA = ("orig", "div")
BRANCHES = tuple(f"{a}_{d}" for a in ARMS for d in DATA)
LABELS = ("fork", *(f"{b}_{t}" for b in BRANCHES for t in (405, 682)))
# The next four registered orders after the four of the symmetric switch, two per rotation.
ORDERS = (2026122805, 2026122806, 2026122807, 2026122808)
# Two families of every frequency tier in both rotations, and both halves span the slot counts.
TREATED = ("vt00", "vt01", "vt02", "vt03", "vt08", "vt09", "vt10", "vt11")
# Fixed by the data alone. prepare() rebuilds every item and refuses any other value.
TRANSFER_ROWS = "9bd465978d7bc88a1213ccd07cab983ed6fedb6100d0fb664c6d02612804d158"
TRANSFER = {
    "k0-s2026122805-m0": "e934da10f8e30a6666602122b6093084b81a98f586cd5df4c6a2f641eab33072",
    "k0-s2026122805-m1": "7047ade05b2b4993cb793b6de1ee8ad7454762207721827491fb6d391f8234ec",
    "k2-s2026122806-m0": "c98e949e08bc2e35df02a35653091e1b62e363fd45d8ff8ed825b41a82efaa01",
    "k2-s2026122806-m1": "4d31bba1fe44f4efeb19ce612a2ebbcb9d27984c726f950eec20765fa0b1d5ea",
    "k0-s2026122807-m0": "e91e121bbaa005987e73525c2402f68c90bc44f8588707a8f0b2d0f8af421a57",
    "k0-s2026122807-m1": "272861ad3f043d4536916374e2656c39a52929baa57c9af91e0327c7d0263e5d",
    "k2-s2026122808-m0": "c6c6e9237aa24179f904b5faad16c19803272e9f1f41cff434f66362349e978b",
    "k2-s2026122808-m1": "f6f11c9a361e1c2b605446c4e86227d8de3b7a649b36cae9bc27c415c79bf987",
}
STREAMS = {
    "k0-s2026122805": "7ac359c13c8526c9c6e681ceb79faae1bfecd24e80c93798f5e2a456a9e2e7a9",
    "k2-s2026122806": "ecd96d6fe559cada48219ce32a2df504356a73ed5134ef53fac7195b808478c5",
    "k0-s2026122807": "c87ddd91accad1f455f79ce8cb29fd369251f03c0832f092be6c7100741095a8",
    "k2-s2026122808": "73aa09c6c6e831817e31d4b4ef87b483d51861402b2f90920a043964421f9076",
}
MONITOR = "3cfe1cd35f1f2d365d21c9747ecbfbbcbc558b399916191f20c99b2b987b4867"


def reassigned(family, design, row, *key):
    """The problem of ``row`` under a uniformly random injective map of the family's names to its slots.

    The pool is the 2n names of the family, fixed and rotating alike, so the draw is the same in
    both mirrors. Constants, premise order and answer are those of ``row``.
    """
    pool = sorted(design["fixed"] + design["rotating"])
    n = len(family["template"]["slots"])
    if len(pool) != 2 * n or len(set(pool)) != 2 * n or len(row["names"]) != n or not set(row["names"]) <= set(pool):
        raise ValueError("Row does not belong to this name design " + row["id"])
    names = probes.vt_task.rng_for(VERSION, *key).sample(pool, n)
    new = probes.render(family, probes.consts_of(family, row, row["names"]), names, row["order_index"])
    if (new["answer"] != row["answer"] or [x[2] for x in new["gold_lines"]] != [x[2] for x in row["gold_lines"]]
            or not order.valid(new, new["target"])):
        raise ValueError("Reassignment changed the problem " + row["id"])
    return {**row, **new, "name_mapping_index": None, "name_mapping_sha256": D(names), "source_id": row["id"]}


def second_half(families, designs, rows, ids):
    """Row keys of events 341*64 onward and the rows that the keys add.

    An event of an untreated family keeps its row. An event of a treated family at position p gets
    the key "<row id>@<p>" and a fresh draw, so a repeated row never repeats its assignment.
    """
    start = HALF * 64
    if len(ids) != 2 * start:
        raise ValueError("Expected one full pass")
    keys, extra = [], {}
    for pos in range(start, len(ids)):
        rid = ids[pos]
        fid = rows[rid]["family_id"]
        if "@" in rid:
            raise ValueError("Row ID collides with the event key format " + rid)
        if fid not in TREATED:
            keys.append(rid)
            continue
        key = f"{rid}@{pos}"
        extra[key] = dict(reassigned(families[fid], designs[fid], rows[rid], "event", fid, rid, pos), id=key)
        keys.append(key)
    if set(extra) & set(rows) or len(extra) != sum(k in extra for k in keys):
        raise ValueError("Key collision")
    return keys, extra


def stream_text(keys, extra):
    return [[k, extra[k]["prompt"], extra[k]["target"]] for k in keys if k in extra]


def monitor_rows(families, designs, panel):
    """The training-M rows of the treated families under one fixed reassignment each."""
    out = []
    for r in panel["monitor"]:
        fid = r["family_id"]
        if fid in TREATED:
            out.append(dict(reassigned(families[fid], designs[fid], r, "monitor", fid, r["id"]), id=r["id"] + "@monitor"))
    if Counter(r["family_id"] for r in out) != Counter({f: 16 for f in TREATED}):
        raise ValueError("Unbalanced reassigned monitor")
    return out


def stream_audit(families, designs, rows, ids, keys, extra):
    """Exposure of the reassigned half: events, distinct maps and slot coverage per treated family."""
    start, out = HALF * 64, {}
    for fid in sorted(families):
        events = [k for k in keys if rows[k.split("@")[0]]["family_id"] == fid]
        item = dict(events=len(events), treated=fid in TREATED,
                    first_half_events=sum(rows[i]["family_id"] == fid for i in ids[:start]))
        if fid in TREATED:
            if any(k not in extra for k in events):
                raise ValueError("Treated event kept its original text")
            slots = Counter((x, s) for k in events for s, x in enumerate(extra[k]["names"]))
            n = len(families[fid]["template"]["slots"])
            pool = designs[fid]["fixed"] + designs[fid]["rotating"]
            item.update(distinct_maps=len({tuple(extra[k]["names"]) for k in events}),
                        name_slot_pairs_seen=len(slots), name_slot_pairs=2 * n * n,
                        min_slots_per_name=min(sum((x, s) in slots for s in range(n)) for x in pool))
        elif any(k in extra for k in events):
            raise ValueError("Untreated event was reassigned")
        out[fid] = item
    return out


def materials(q, training, plan, exp, panel):
    """Training rows, the event order, the reassigned second half and its monitor for one prefix."""
    rows, ids = ch.curriculum(q, training, exp)
    families = probes.load(q / "order/vt")["families"]
    designs = mixed_data.design(families, exp["mirror"])
    keys, extra = second_half(families, designs, rows, ids)
    if D(stream_text(keys, extra)) != plan["streams"][f"k{exp['rotation']}-s{exp['seed']}"]:
        raise ValueError("Reassigned second half differs from the registered text")
    probe = monitor_rows(families, designs, panel)
    if D([[r["id"], r["prompt"], r["target"]] for r in probe]) != plan["monitor"]:
        raise ValueError("Reassigned monitor differs from the registered text")
    return rows, ids, keys, extra, probe


def build_plan(c, t):
    inputs = ch.run.load(c / "input_plan.json")
    training = ch.tt.checked(t)
    if D(inputs) != sym.INPUT_PLAN or D(inputs["spec"]) != D(ch.specification(training)):
        raise ValueError("Frozen 300M recipe or instrumentation changed")
    jobs = {k: e for k, e in training["jobs"].items() if e["seed"] in ORDERS}
    if len(jobs) != 16 or sorted({e["rotation"] for e in jobs.values()}) != [0, 2]:
        raise ValueError("Expected 16 prefixes over two rotations")
    lrs = {k: [v * sym.factor(i) for i in range(682)] for k, v in {**ch.mixed.LR, "aux": sym.AUX}.items()}
    return dict(schema=1, experiment=VERSION, prior=sym.INPUT_PLAN, jobs=jobs,
                panels=dict(grid=inputs["grid"], transfer=TRANSFER), transfer_rows=TRANSFER_ROWS,
                streams=STREAMS, monitor=MONITOR, treated=list(TREATED), branches=list(BRANCHES),
                code={n: probes.sha(HERE / (n + ".py")) for n in ("ch_dataswitch", "ch_symmetric")},
                schedule=lrs, half_steps=HALF, warmup_per_half=sym.WARMUP, points=[341, 405, 682],
                evaluation="full grid 2048 + transfer 512 + training M 256 + reassigned M 128",
                assignment="A = AdamW 1e-4, M = Muon 1e-3, aux AdamW 3e-5; two continuous shadow histories",
                data="orig = events 21825..43648 as scheduled; div = the same events, treated families redrawn per event",
                endpoint="step 682, first-half Muon effect under div minus under orig, neutral C and Rebind, "
                         "treated and untreated families separately")


def prepare(q, t, c, source):
    """Copy the frozen grid, rebuild every data-only item and register the plan. CPU only."""
    import torch
    c.mkdir(parents=True, exist_ok=True)
    for name in ("input_plan.json", "grid.json.gz"):
        if not (c / name).exists():
            shutil.copyfile(source / name, c / name)
    plan = build_plan(c, t)
    training = ch.tt.checked(t)
    ch.get_panel(c, plan["panels"], "grid")
    families = probes.load(q / "order/vt")["families"]
    if set(TREATED) - set(families) or len(families) != 16:
        raise ValueError("Unknown treated family")
    audit = {}
    for seed in ORDERS:
        texts = []
        for mirror in (0, 1):
            exp = next(e for e in plan["jobs"].values() if e["seed"] == seed and e["mirror"] == mirror)
            stem = f"k{exp['rotation']}-s{seed}-m{mirror}"
            rows, ids = ch.curriculum(q, training, exp)
            panel = ch.ch_transfer.panel(q, exp["rotation"], mirror, rows, ids, seen_by=HALF)
            if D(panel) != TRANSFER[stem] or panel["audit"]["transfer_sha256"] != TRANSFER_ROWS:
                raise ValueError("Transfer panel differs from the registered one " + stem)
            ch.run.save(c / "panels" / (stem + ".json.gz"), panel)
            designs = mixed_data.design(families, mirror)
            keys, extra = second_half(families, designs, rows, ids)
            texts.append(stream_text(keys, extra))
            # The monitor reads constants and premise order only, so it is one text for every prefix.
            if D([[r["id"], r["prompt"], r["target"]] for r in monitor_rows(families, designs, panel)]) != MONITOR:
                raise ValueError("Reassigned monitor differs from the registered one " + stem)
            audit[stem] = dict(panel=panel["audit"], stream=stream_audit(families, designs, rows, ids, keys, extra))
            print("audited", stem, len(extra), "reassigned events", flush=True)
        name = f"k{exp['rotation']}-s{seed}"
        if texts[0] != texts[1] or D(texts[0]) != STREAMS[name]:
            raise ValueError("Reassigned text differs between mirrors or from the registered one " + name)
    for name, lrs in plan["schedule"].items():
        o = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=max(lrs))
        s = sym.schedule(o)
        for i, rate in enumerate(lrs):
            if s.last_epoch != i or o.param_groups[0]["lr"] != rate:
                raise ValueError((name, i, rate))
            o.step()
            s.step()
    dst = c / "plan.json"
    if dst.exists() and D(ch.run.load(dst)) != D(plan):
        raise ValueError("Incompatible existing plan")
    ch.run.save(c / "audit.json", audit)
    ch.run.save(dst, plan)
    print("verified", D(plan), "16 prefixes, 64 suffixes, 144 evaluations", flush=True)


def check_data(metrics, data):
    for i, row in enumerate(metrics):
        if row["data"] != ("orig" if i < HALF else data):
            raise ValueError(f"Wrong data stream at update {i + 1}")


def train(q, t, c, training, plan, key, path, device, meta, smoke=False):
    import torch
    sys.path.insert(0, str(probes.VT))
    import train_surface as tr
    if Path(tr.__file__).resolve() != (probes.VT / "train_surface.py").resolve():
        raise ValueError("Unregistered trainer")
    exp = meta["experiment"]
    parent, mirror = exp["arm"], exp["mirror"]
    grid = ch.get_panel(c, plan["panels"], "grid")
    panel = ch.get_panel(c, plan["panels"], "transfer", key.rsplit("-", 1)[0])
    rows, ids, keys, extra, probe = materials(q, training, plan, exp, panel)
    base, receipt = ch.sources.stage(ch.mixed.GROUP, "base")
    if receipt != training["base"]:
        raise ValueError("Base checkpoint mismatch")

    def config(arm):
        return tr.TrainConfig(base, Path("train.jsonl"), Path("dev_monitor.jsonl"), path,
                              optimizer=arm, main_lr=ch.mixed.LR[arm], aux_lr=sym.AUX, steps=682,
                              schedule_total_steps=682, microbatch_size=16, seed=20261022, matmul_precision="tf32")
    tr._seed_everything(20261022)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    tok = tr._load_tokenizer(base)

    def encode(row):
        item = tr.encode_example(row, tok, max_context=2048, max_prompt_tokens=1024, max_target_tokens=768)
        return {k: item[k] for k in ("input_ids", "labels")}
    encoded = {rid: encode(rows[rid]) for rid in sorted(set(ids))}
    ref = ch.run.load(q / f"mixed/mixed/runs/k{exp['rotation']}-o22-m{mirror}-{parent}/trained.json")
    if len(ids) != 43648 or D(encoded) != ref["encoding_sha256"]:
        raise ValueError("Training events or token encodings differ")
    if len(keys) != HALF * 64 or set(extra) & set(encoded):
        raise ValueError("Malformed reassigned half")
    # One table for both streams. The keys of reassigned events never collide with row IDs.
    table = dict(encoded)
    table.update({k: encode(extra[k]) for k in sorted(extra)})
    streams = {"orig": ids, "div": ids[:HALF * 64] + keys}
    sets = {name: dict(panel, monitor=[r for r in panel["monitor"] if (r["family_id"] in TREATED) == (name == "treated")])
            for name in ("treated", "untreated")}
    sets["reassigned"] = dict(panel, monitor=probe)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = tr._load_model(base, device, "sdpa").train()
    a, aux, pa = tr._optimizers(model, config("adamw"))
    m, _, pm = tr._optimizers(model, config("muon"))
    if any(p["hidden_matrix_count"] != 224 or not p["unique_coverage_pass"] for p in (pa, pm)):
        raise ValueError("Parameter partition mismatch")
    engine = ch.ch_optim.Shadow(a, m, parent)
    opts = (a, m, aux)
    sched = [sym.schedule(o) for o in opts]
    with ch.inference():
        reader, rtok = ch.run.load_model(base, device)
        reader.eval()
    identity = D([meta["plan"], key, smoke])
    fork = path / "fork.pt"

    if smoke:
        # Real batches of both streams under both policies, then every evaluator on a few rows.
        log = []
        for i, (arm, data) in enumerate(((parent, "orig"), ("adamw", "div"), ("muon", "div"))):
            engine.arm = arm
            j = i if data == "orig" else HALF + i
            batch = streams[data][64 * j:64 * (j + 1)]
            if data == "div" and not any(k in extra for k in batch):
                raise ValueError("Smoke batch holds no reassigned event")
            v = ch.mixed.step_model(model, tr, (engine, aux), sched, table, batch, pad, device, micro=16)
            log.append(dict(step=i + 1, arm=arm, data=data, **v))
            print("SMOKE STEP", key, arm, data, v, flush=True)
        ch.save_state(path / "smoke.pt", model, opts, sched, log, identity)
        small = dict(grid, rows=grid["rows"][:16])
        with ch.inference():
            reader.load_state_dict(model.state_dict(), strict=True)
            losses = {name: ch.ch_transfer.monitor(reader, rtok, dict(sub, monitor=sub["monitor"][:8]))
                      for name, sub in (("all", panel), *sets.items())}
            moved = ch.ch_transfer.evaluate(reader, rtok, dict(panel, transfer=panel["transfer"][:8]), batch=ch.BATCH)
            pairs = ch.ch_grid.evaluate(reader, rtok, small, mirror, batch=ch.BATCH, decode=True)
        (path / "smoke.pt").unlink()
        if len(moved["predictions"]) != 8 or len(pairs["rows"]) != 16 or not all(map(math.isfinite, losses.values())):
            raise ValueError("Smoke readout is incomplete")
        return dict(smoke=True, steps=log, monitors=losses, transfer=moved["macro"], grid=pairs["pooled"],
                    reassigned_events=len(extra), tokens={d: sum(sum(x != -100 for x in table[k]["labels"][1:])
                                                               for k in streams[d]) for d in DATA})

    def advance(history, arm, data, end, ck, ckid):
        engine.arm = arm
        sym.check_rates(history, parent, arm)
        check_data(history, data)
        stream = streams[data]
        for i in range(len(history), end):
            if any(s.last_epoch != i for s in sched):
                raise ValueError("Incorrect LR position after resume")
            v = ch.mixed.step_model(model, tr, (engine, aux), sched, table, stream[64 * i:64 * (i + 1)], pad, device,
                                    micro=16)
            if v["lr"] != ch.mixed.LR[arm] * sym.factor(i) or v["aux_lr"] != sym.AUX * sym.factor(i):
                raise ValueError(f"Bad LR at {i + 1}")
            history.append(dict(step=i + 1, arm=arm, data=data if i >= HALF else "orig", **v))
            if i % 25 == 0 or i + 1 == end or i in (341, 365):
                print("STEP", key, arm, data, i + 1, v, flush=True)
                ch.run.save(path / (ck.stem + ".json"), history)
            if i + 1 in (170, 341, 405, 511, 682):
                p = engine.ps[0]
                if int(a.state[p]["step"]) != i + 1 or int(m.state[p]["step"]) != i + 1:
                    raise ValueError("Discontinuous optimizer state")
                ch.save_state(ck, model, opts, sched, history, ckid)
        sym.check_rates(history, parent, arm)
        check_data(history, data)
        if len(history) != end or (end == 682 and data == "orig"
                                   and sum(r["target_tokens"] for r in history) != ref["target_tokens"]):
            raise ValueError("Wrong token exposure or endpoint")
        return history

    def endpoint(label, history):
        stamp = D([identity, label, history])
        dest = path / (label + ".json.gz")
        if dest.exists():
            if ch.run.load(dest)["receipt"] != stamp:
                raise ValueError("Mismatched completed readout")
            return
        print("EVAL", key, label, flush=True)
        model.zero_grad(set_to_none=True)
        with ch.inference():
            reader.load_state_dict(model.state_dict(), strict=True)
            loss = ch.ch_transfer.monitor(reader, rtok, panel)
            parts = {name: ch.ch_transfer.monitor(reader, rtok, sub) for name, sub in sets.items()}
            transfer = ch.ch_transfer.evaluate(reader, rtok, panel, batch=ch.BATCH)
        gridout = ch.readout(path, label, reader, rtok, grid, mirror, stamp)
        if len(transfer["predictions"]) != 512 or not all(map(math.isfinite, (loss, *parts.values()))):
            raise ValueError("Incomplete transfer readout")
        packet = dict(identity=identity, label=label, receipt=stamp, meta=meta, step=len(history),
                      metrics=history, monitor=loss, monitors=parts, grid=gridout, transfer=transfer)
        ch.run.save(dest, packet)
        print("EVALUATED", key, label, "train_M", loss, parts, flush=True)

    history = ch.restore(fork, model, opts, sched, identity) if fork.exists() else []
    advance(history, parent, "orig", HALF, fork, identity)
    endpoint("fork", history)
    print("FORK", key, HALF, flush=True)
    # Counterbalance the suffix order across mirrors. Every suffix restores the same saved state.
    for arm in (ARMS if mirror == 0 else ARMS[::-1]):
        for data in DATA:
            name = f"{arm}_{data}"
            ck = path / (name + ".pt")
            ckid = D([identity, arm, data])
            if (path / (name + "_682.json.gz")).exists():
                continue
            metrics = (ch.restore(ck, model, opts, sched, ckid) if ck.exists()
                       else ch.restore(fork, model, opts, sched, identity))
            if metrics[:HALF] != history:
                raise ValueError("Prefix changed")
            if len(metrics) <= 405:
                advance(metrics, arm, data, 405, ck, ckid)
                endpoint(name + "_405", metrics)
            elif not (path / (name + "_405.json.gz")).exists():
                raise ValueError("No checkpoint readout at 405")
            advance(metrics, arm, data, 682, ck, ckid)
            endpoint(name + "_682", metrics)
            ck.unlink(missing_ok=True)
    results = {}
    for label in LABELS:
        report = ch.run.load(path / (label + ".json.gz"))
        expected = HALF if label == "fork" else int(label.rsplit("_", 1)[1])
        arm, data = (parent, "orig") if label == "fork" else label.split("_")[:2]
        if (report["identity"] != identity or report["metrics"][:HALF] != history or
                report["step"] != expected or report["receipt"] != D([identity, label, report["metrics"]])):
            raise ValueError("Endpoint is not on this fork")
        sym.check_rates(report["metrics"], parent, arm)
        check_data(report["metrics"], data)
        results[label] = dict(step=expected, monitor=report["monitor"], monitors=report["monitors"],
                              pooled=report["grid"]["pooled"], by_family=report["grid"]["by_family"],
                              transfer=report["transfer"]["macro"],
                              target_tokens=sum(r["target_tokens"] for r in report["metrics"]))
    return results


def smoke(q, t, c, plan):
    """A few real updates and readouts of one Muon prefix. Writes under smoke/, never under runs/."""
    import torch
    import transformers
    training = ch.tt.checked(t)
    if D(plan) != D(build_plan(c, t)):
        raise ValueError("Queue protocol mismatch")
    device = ch.run.setup()
    key = next(k for k, e in sorted(plan["jobs"].items()) if e["arm"] == "muon")
    path = c / "smoke" / key
    path.mkdir(parents=True, exist_ok=True)
    meta = dict(plan=D(plan), key=key, experiment=plan["jobs"][key], gpu=torch.cuda.get_device_name(0),
                start=time.time(), torch=str(torch.__version__), transformers=transformers.__version__)
    result = train(q, t, c, training, plan, key, path, device, meta, smoke=True)
    ch.run.save(path / "smoke.json", dict(meta=meta, end=time.time(), result=result))
    print("SMOKE PASSED", key, {k: result[k] for k in ("monitors", "tokens", "reassigned_events")}, flush=True)


def worker(q, t, c, plan):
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
        # Finish started prefixes first. Keep the four prefixes of one order on one GPU family.
        started = (c / "runs" / key / "running.json").exists()
        return (not started, int((p in (1, 2)) != ("H200" in gpu)), p, e["mirror"], e["arm"])
    for key in sorted(plan["jobs"], key=priority):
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
            for name in ("fork", *BRANCHES):
                (path / (name + ".pt")).unlink(missing_ok=True)
            print("DONE", key, flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    print("No remaining unlocked tasks")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("prepare", "smoke", "worker", "status"))
    args = parser.parse_args()
    q, t, c = (Path(os.environ[n]).resolve() for n in ("Q", "T", "B"))
    if args.action == "prepare":
        prepare(q, t, c, Path(os.environ["S"]).resolve())
        return
    plan = ch.run.load(c / "plan.json")
    if args.action == "smoke":
        smoke(q, t, c, plan)
    elif args.action == "worker":
        worker(q, t, c, plan)
    else:
        for label in LABELS:
            print(label, len(list(c.glob("runs/*/" + label + ".json.gz"))), "/16")
        print("complete prefixes", len(list(c.glob("runs/*/done.json"))), "/16")


if __name__ == "__main__":
    main()
