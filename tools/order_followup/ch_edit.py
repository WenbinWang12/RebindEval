"""Edits of the end points that the rate ladder keeps. No training, readouts only.

See FOLLOWUP_20261230_FG.md, part G. For one order and mirror the base and three kept end points of
part F are loaded. Every state is built from them on the CPU in FP32, loaded into one evaluation
model and read like a step before the last one of part F: training M, the 512 paired generations
and the pair grid, on the panels of that order and mirror.

    scale     the hidden displacement of one end point times alpha
    exchange  the hidden displacement of one end point of a pair at the per-matrix length of the other
    plant     one end point of a pair with a group of hidden matrices taken from the other
"""
import argparse
import gc
import hashlib
import math
import os
from pathlib import Path
import sys
import time

from . import ch_run as ch, ch_symmetric as sym, probes

D = ch.D
HERE = Path(__file__).resolve().parent
VERSION = "ch-edit-v1"
SOURCE = "ch-rates-v1"
TAG = {1e-4: "1e-4", 5e-4: "5e-4", 1e-3: "1e-3"}
ADAMW = ("adamw", 1e-4)
# The cells whose kept end points are edited, and the pairs (A, M) of an AdamW and a Muon end point.
CELLS = (ADAMW, ("muon", 5e-4), ("muon", 1e-3))
PAIRS = {"P1": (ADAMW, ("muon", 1e-3)), "P2": (ADAMW, ("muon", 5e-4))}
ALPHAS = (0.5, 0.75, 1.0, 1.25)
EXCHANGED = ("mdir_alen", "adir_mlen")
LAYERS, QUARTER = 32, 8
DEPTH = ("d1", "d2", "d3", "d4")
TYPES = ("attn", "mlp")
MODULES = {"self_attn": "attn", "mlp": "mlp"}
GROUPS = (*DEPTH, *TYPES, *(f"{d}.{t}" for d in DEPTH for t in TYPES), "all")
LAST = "step_682"
SMOKE = ("end-adamw-lr1e-4", "exchange-P1-mdir_alen", "exchange-P1-adir_mlen", "scale-muon-lr1e-3-a0.5",
         "plant-P1-hostA-d2.attn", "plant-P1-hostM-all")


def tag(cell):
    return f"{cell[0]}-lr{TAG[cell[1]]}"


def states():
    """Every state of one order and mirror, in the order of the work: name -> recipe."""
    out = {}
    for cell in CELLS:
        out["end-" + tag(cell)] = dict(kind="end", cell=list(cell))
    for pair in PAIRS:
        for which in EXCHANGED:
            out[f"exchange-{pair}-{which}"] = dict(kind="exchange", pair=pair, which=which)
    for cell in CELLS:
        for alpha in ALPHAS:
            if alpha != 1:
                out[f"scale-{tag(cell)}-a{alpha:g}"] = dict(kind="scale", cell=list(cell), alpha=alpha)
    for pair in PAIRS:
        for group in GROUPS:
            for host in "AM":
                out[f"plant-{pair}-host{host}-{group}"] = dict(kind="plant", pair=pair, host=host, group=group)
    return out


def needs(recipe):
    """The cells whose end points a recipe reads."""
    return [tuple(recipe["cell"])] if "cell" in recipe else list(PAIRS[recipe["pair"]])


def members(state):
    """The hidden matrices of every group, by their names model.layers.<layer>.<module>.<matrix>.weight."""
    names = [k for k, v in state.items() if k.startswith("model.layers.") and v.ndim == 2]
    out = {g: [] for g in GROUPS}
    for n in names:
        parts = n.split(".")
        depth, kind = DEPTH[int(parts[2]) // QUARTER], MODULES[parts[3]]
        for g in (depth, kind, f"{depth}.{kind}", "all"):
            out[g].append(n)
    sizes = {g: len(v) for g, v in out.items()}
    expected = {"all": 7 * LAYERS, "attn": 4 * LAYERS, "mlp": 3 * LAYERS, **{d: 7 * QUARTER for d in DEPTH},
                **{f"{d}.attn": 4 * QUARTER for d in DEPTH}, **{f"{d}.mlp": 3 * QUARTER for d in DEPTH}}
    if sizes != expected:
        raise ValueError("Unexpected hidden matrices " + str(sizes))
    return out


def moved(state, base, names):
    """Frobenius distance of every named matrix from the base, taken as the runs of part F take it."""
    return [math.sqrt(float((state[n] - base[n]).double().pow(2).sum())) for n in names]


def build(recipe, base, ends, groups):
    """The state dictionary of one recipe. ``ends`` maps a cell to its kept state dictionary.

    Tensors that the edit leaves alone are shared with the end point they come from, never copied.
    """
    import torch
    kind, hidden = recipe["kind"], groups["all"]
    with torch.no_grad():
        if kind == "end":
            return ends[tuple(recipe["cell"])]
        if kind == "scale":
            host = ends[tuple(recipe["cell"])]
            out = dict(host)
            for n in hidden:
                w = base[n].double()
                out[n] = (w + recipe["alpha"] * (host[n].double() - w)).float()
            return out
        a, m = (ends[c] for c in PAIRS[recipe["pair"]])
        if kind == "exchange":
            # mdir_alen: where Muon went, as far as AdamW went in that matrix. The other parameters follow the direction.
            host, other = {"mdir_alen": (m, a), "adir_mlen": (a, m)}[recipe["which"]]
            out = dict(host)
            for n in hidden:
                w = base[n].double()
                way, far = host[n].double() - w, (other[n].double() - w).norm()
                if not float(way.norm()) > 0:
                    raise ValueError("A hidden matrix did not move: " + n)
                out[n] = (w + way * (far / way.norm())).float()
            return out
        if kind == "plant":
            host, donor = {"A": (a, m), "M": (m, a)}[recipe["host"]]
            out = dict(host)
            for n in groups[recipe["group"]]:
                out[n] = donor[n]
            return out
    raise ValueError("Unknown recipe " + str(recipe))


def audit(recipe, state, base, ends, groups):
    """Check a built state against its definition. Returns the distance of every hidden matrix from the base."""
    import torch
    kind, hidden = recipe["kind"], groups["all"]
    far = moved(state, base, hidden)
    if set(state) != set(base) or any(state[k].shape != base[k].shape or state[k].dtype != base[k].dtype for k in base):
        raise ValueError("A state does not have the parameters of the base")

    def close(x, y):
        return all(math.isclose(u, v, rel_tol=1e-4) for u, v in zip(x, y, strict=True))
    if kind == "end":
        ok = state is ends[tuple(recipe["cell"])]
    elif kind == "scale":
        host = ends[tuple(recipe["cell"])]
        ok = (close(far, [recipe["alpha"] * x for x in moved(host, base, hidden)])
              and all(state[k] is host[k] for k in state if k not in hidden))
    elif kind == "exchange":
        a, m = (ends[c] for c in PAIRS[recipe["pair"]])
        host, other = {"mdir_alen": (m, a), "adir_mlen": (a, m)}[recipe["which"]]
        cosine = []
        for n in hidden:
            x, y = (state[n] - base[n]).double().flatten(), (host[n] - base[n]).double().flatten()
            cosine.append(float(x @ y / (x.norm() * y.norm())))
        ok = (close(far, moved(other, base, hidden)) and min(cosine) > 1 - 1e-6
              and all(state[k] is host[k] for k in state if k not in hidden))
    else:
        a, m = (ends[c] for c in PAIRS[recipe["pair"]])
        host, donor = {"A": (a, m), "M": (m, a)}[recipe["host"]]
        inside = set(groups[recipe["group"]])
        ok = all(state[k] is (donor if k in inside else host)[k] for k in state)
    if not ok or not all(math.isfinite(x) for x in far) or any(not torch.isfinite(state[n]).all() for n in hidden):
        raise ValueError("A built state does not match its recipe: " + str(recipe))
    return far


def distance(far, groups):
    """The hidden displacement of a state: in all, per matrix and per group."""
    where = {n: i for i, n in enumerate(groups["all"])}
    return dict(norm=math.sqrt(sum(x * x for x in far)), by_matrix=far,
                by_group={g: math.sqrt(sum(far[where[n]] ** 2 for n in names)) for g, names in groups.items()})


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def units(source):
    """The order and mirror cells of part F: name -> (rotation, seed, mirror, run key of every edited cell)."""
    out = {}
    for key, e in source["jobs"].items():
        cell = (e["arm"], e["lr"])
        if cell in CELLS:
            name = f"k{e['rotation']}-s{e['seed']}-m{e['mirror']}"
            out.setdefault(name, dict(rotation=e["rotation"], seed=e["seed"], mirror=e["mirror"], runs={}))["runs"][tag(cell)] = key
    if len(out) != 4 or any(sorted(u["runs"]) != sorted(map(tag, CELLS)) for u in out.values()):
        raise ValueError("Expected the three edited cells in four order and mirror cells of part F")
    return dict(sorted(out.items()))


def build_plan(r, t):
    source = ch.run.load(r / "plan.json")
    inputs = ch.run.load(r / "input_plan.json")
    training = ch.tt.checked(t)
    if (source["experiment"] != SOURCE or D(inputs) != sym.INPUT_PLAN
            or D(inputs["spec"]) != D(ch.specification(training))):
        raise ValueError("Not the rate ladder, or the frozen 300M recipe or instrumentation changed")
    recipes = states()
    if len(recipes) != 76 or sum(v["kind"] == "plant" for v in recipes.values()) != 60:
        raise ValueError("Expected 76 states for an order and mirror")
    return dict(schema=1, experiment=VERSION, source=D(source), units=units(source), states=recipes,
                panels=source["panels"], alphas=list(ALPHAS), cells=[list(c) for c in CELLS],
                pairs={k: [list(c) for c in v] for k, v in PAIRS.items()}, groups=list(GROUPS),
                depth="layers in four blocks of eight, by the layer index of the matrix name",
                code={n: probes.sha(HERE / (n + ".py")) for n in ("ch_edit",)},
                evaluation="every state: transfer 512 + pair grid 2048 + training M 256, evaluation FP32",
                policy="states are built on the CPU in FP32 from the base and the kept step-682 weights of one order and mirror")


def prepare(r, t, c):
    """Register the plan. CPU only. Needs the plan of part F, not its runs."""
    plan = build_plan(r, t)
    for name in plan["units"]:
        panel = ch.get_panel(r, plan["panels"], "transfer", name)
        if len(panel["transfer"]) != 512 or len(panel["monitor"]) != 256:
            raise ValueError("Unexpected panel size " + name)
    if len(ch.get_panel(r, plan["panels"], "grid")["rows"]) != 2048:
        raise ValueError("Unexpected grid size")
    c.mkdir(parents=True, exist_ok=True)
    dst = c / "plan.json"
    if dst.exists() and D(ch.run.load(dst)) != D(plan):
        raise ValueError("Incompatible existing plan")
    ch.run.save(dst, plan)
    print("verified", D(plan), len(plan["units"]), "order and mirror cells,", len(plan["states"]), "states each", flush=True)


def ready(r, plan, name):
    """Whether part F has finished the three runs of a unit and kept their weights."""
    for key in plan["units"][name]["runs"].values():
        done = r / "runs" / key / "done.json"
        if not done.exists():
            return False
        kept = ch.run.load(done)["result"].get("weights")
        if not kept or "sha256" not in kept or not (r / "runs" / key / kept["file"]).exists():
            return False
    return True


def load_end(r, plan, key, base, hidden):
    """A kept end point, tied to its run by its receipt and to the base by its stored displacement."""
    import torch
    folder = r / "runs" / key
    done = ch.run.load(folder / "done.json")
    kept = done["result"]["weights"]
    if done["meta"]["plan"] != plan["source"] or done["meta"]["key"] != key:
        raise ValueError("Receipt of another plan: " + key)
    path = folder / kept["file"]
    if path.stat().st_size != kept["bytes"] or file_sha(path) != kept["sha256"]:
        raise ValueError("Kept weights differ from their receipt: " + key)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if set(state) != set(base) or any(state[k].shape != base[k].shape or state[k].dtype != base[k].dtype for k in base):
        raise ValueError("Kept weights do not have the parameters of the base: " + key)
    # The run logged its matrices in the order of its own model, which is the order of the file it kept.
    own = [k for k, v in state.items() if k.startswith("model.layers.") and v.ndim == 2]
    packet = ch.run.load(folder / (LAST + ".json.gz"))
    stored = packet["displacement"]["by_matrix"]
    if packet["meta"]["key"] != key or sorted(own) != sorted(hidden) or not all(
            math.isclose(x, y, rel_tol=1e-6) for x, y in zip(moved(state, base, own), stored, strict=True)):
        raise ValueError("Kept weights are not at the stored distance from this base: " + key)
    summary = dict(monitor=packet["monitor"], macro=packet["transfer"]["macro"], pooled=packet["grid"]["pooled"])
    return state, kept["sha256"], summary


def evaluate(reader, rtok, state, panel, grid, mirror):
    with ch.inference():
        reader.load_state_dict(state, strict=True)
        loss = ch.ch_transfer.monitor(reader, rtok, panel)
        transfer = ch.ch_transfer.evaluate(reader, rtok, panel, batch=ch.BATCH)
        out = ch.ch_grid.evaluate(reader, rtok, grid, mirror, batch=ch.BATCH)
    return loss, transfer, {k: out[k] for k in ("sha256", "rows", "pooled", "by_family")}


def stage(training, device):
    """The evaluation model at the base, its tokenizer and the base weights on the CPU."""
    # Training M is scored with the encoder of the frozen trainer.
    sys.path.insert(0, str(probes.VT))
    import train_surface as tr
    if Path(tr.__file__).resolve() != (probes.VT / "train_surface.py").resolve():
        raise ValueError("Unregistered trainer")
    base, receipt = ch.sources.stage(ch.mixed.GROUP, "base")
    if receipt != training["base"]:
        raise ValueError("Base checkpoint mismatch")
    with ch.inference():
        reader, rtok = ch.run.load_model(base, device)
        reader.eval()
    start = {k: v.detach().cpu().clone() for k, v in reader.state_dict().items()}
    return reader, rtok, start


def load_unit(r, plan, name, start, groups):
    ends, shas, stored = {}, {}, {}
    for cell in CELLS:
        key = plan["units"][name]["runs"][tag(cell)]
        ends[cell], shas[tag(cell)], stored[tag(cell)] = load_end(r, plan, key, start, groups["all"])
        print("LOADED", name, key, flush=True)
    return ends, shas, stored


def run_unit(r, c, plan, name, reader, rtok, start, groups, meta, only=None, small=None):
    """Evaluate the states of one order and mirror. Finished states are kept and not repeated."""
    unit = plan["units"][name]
    grid = ch.get_panel(r, plan["panels"], "grid")
    panel = ch.get_panel(r, plan["panels"], "transfer", name)
    if small:
        grid = dict(grid, rows=grid["rows"][:small[0]])
        panel = dict(panel, monitor=panel["monitor"][:small[1]], transfer=panel["transfer"][:small[1]])
    ends, shas, stored = load_unit(r, plan, name, start, groups)
    identity = D([meta["plan"], name, bool(small)])
    path = c / ("smoke" if small else "runs") / name
    results = {}
    for label, recipe in plan["states"].items():
        if only and label not in only:
            continue
        sources = {tag(cell): shas[tag(cell)] for cell in needs(recipe)}
        stamp = D([identity, label, recipe, sources])
        dest = path / (label + ".json.gz")
        if dest.exists():
            packet = ch.run.load(dest)
            if packet["receipt"] != stamp:
                raise ValueError("Mismatched completed state " + label)
        else:
            began = time.time()
            state = build(recipe, start, ends, groups)
            far = distance(audit(recipe, state, start, ends, groups), groups)
            loss, transfer, gridout = evaluate(reader, rtok, state, panel, grid, unit["mirror"])
            del state
            if (len(transfer["predictions"]) != len(panel["transfer"]) or len(gridout["rows"]) != len(grid["rows"])
                    or not math.isfinite(loss + far["norm"])):
                raise ValueError("Incomplete readout of " + label)
            packet = dict(identity=identity, label=label, receipt=stamp, meta=meta, unit=name, recipe=recipe,
                          sources=sources, monitor=loss, displacement=far, grid=gridout, transfer=transfer)
            if recipe["kind"] == "end":
                packet["stored"] = stored[tag(tuple(recipe["cell"]))]
            ch.run.save(dest, packet)
            print("EVALUATED", name, label, "train_M", loss, "displacement", far["norm"],
                  "seconds", round(time.time() - began, 1), flush=True)
        results[label] = dict(monitor=packet["monitor"], displacement=packet["displacement"]["norm"],
                              transfer=packet["transfer"]["macro"], pooled=packet["grid"]["pooled"])
    return results, shas


def smoke(t, r, c, plan):
    """One state of every kind of the first ready unit, on a few rows. Writes under smoke/, never under runs/."""
    import torch
    training = ch.tt.checked(t)
    if D(plan) != D(build_plan(r, t)):
        raise ValueError("Queue protocol mismatch")
    device = ch.run.setup()
    name = next((n for n in plan["units"] if ready(r, plan, n)), None)
    if name is None:
        raise ValueError("No order and mirror of part F has its three end points yet")
    reader, rtok, start = stage(training, device)
    groups = members(start)
    meta = dict(plan=D(plan), unit=name, gpu=torch.cuda.get_device_name(0), start=time.time())
    results, _ = run_unit(r, c, plan, name, reader, rtok, start, groups, meta, only=SMOKE, small=(16, 8))
    if sorted(results) != sorted(SMOKE) or not all(math.isfinite(v["monitor"]) for v in results.values()):
        raise ValueError("Smoke readout is incomplete")
    ch.run.save(c / "smoke" / name / "smoke.json", dict(meta=meta, end=time.time(), result=results))
    for label in SMOKE:
        print("SMOKE", label, "train_M", results[label]["monitor"], "displacement", results[label]["displacement"], flush=True)
    print("SMOKE PASSED", name, "seconds", round(time.time() - meta["start"], 1), flush=True)


def worker(t, r, c, plan):
    import fcntl
    import torch
    import transformers
    training = ch.tt.checked(t)
    if D(plan) != D(build_plan(r, t)):
        raise ValueError("Queue protocol mismatch")
    device = ch.run.setup()
    gpu = torch.cuda.get_device_name(0)
    reader = None
    # Finish started units first.
    for name in sorted(plan["units"], key=lambda n: (not (c / "runs" / n / "running.json").exists(), n)):
        path = c / "runs" / name
        path.mkdir(parents=True, exist_ok=True)
        with (path / "lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            done = path / "done.json"
            if done.exists():
                if ch.run.load(done)["meta"]["plan"] != D(plan):
                    raise ValueError("Invalid unit receipt")
                continue
            if not ready(r, plan, name):
                print("NOT READY", name, flush=True)
                continue
            if reader is None:
                reader, rtok, start = stage(training, device)
                groups = members(start)
            meta = dict(plan=D(plan), unit=name, gpu=gpu, start=time.time(), torch=str(torch.__version__),
                        transformers=transformers.__version__, worker=os.environ.get("GPUQ_JOB", "unknown"))
            print("START", name, gpu, meta["plan"], flush=True)
            ch.run.save(path / "running.json", meta)
            results, shas = run_unit(r, c, plan, name, reader, rtok, start, groups, meta)
            if sorted(results) != sorted(plan["states"]):
                raise ValueError("A unit ended without all of its states")
            ch.run.save(done, dict(meta=meta, end=time.time(), sources=shas, names=groups["all"], result=results))
            print("DONE", name, flush=True)
            gc.collect()
    print("No remaining unlocked tasks")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("prepare", "smoke", "worker", "status"))
    args = parser.parse_args()
    t, r, c = (Path(os.environ[n]).resolve() for n in ("T", "R", "G"))
    if args.action == "prepare":
        prepare(r, t, c)
        return
    plan = ch.run.load(c / "plan.json")
    if args.action == "smoke":
        smoke(t, r, c, plan)
    elif args.action == "worker":
        worker(t, r, c, plan)
    else:
        for name in plan["units"]:
            have = sum((c / "runs" / name / (label + ".json.gz")).exists() for label in plan["states"])
            print(name, "ready" if ready(r, plan, name) else "waiting for part F", "states", have, "/", len(plan["states"]),
                  "complete" if (c / "runs" / name / "done.json").exists() else "")


if __name__ == "__main__":
    main()
