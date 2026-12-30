"""Edits between the end points of AdamW at three rates. No training, readouts only.

See FOLLOWUP_20261230_HI.md, part I. Part G edited the end point of AdamW at 1e-4 next to those of
Muon. Here the same edits are made between AdamW at 1e-4 and AdamW at 2e-4 and 3e-4, the end
points of part F that the same optimizer took farther from the base. For one order and mirror the
base and the three kept end points are loaded. Every state is built from them on the CPU in FP32
with the code of part G, loaded into one evaluation model and read like a step before the last one
of part F.

    scale   the hidden displacement of one of the two farther end points times alpha
    plant   one end point of a pair with a group of hidden matrices taken from the other
"""
import argparse
import gc
import math
import os
from pathlib import Path
import time

from . import ch_edit as ed, ch_run as ch, ch_symmetric as sym, probes

D = ch.D
HERE = Path(__file__).resolve().parent
VERSION = "ch-edit-adamw-v1"
SOURCE = ed.SOURCE
TAG = {1e-4: "1e-4", 2e-4: "2e-4", 3e-4: "3e-4"}
NEAR = ("adamw", 1e-4)
CELLS = (NEAR, ("adamw", 2e-4), ("adamw", 3e-4))
# The pairs (N, F) of the end point that stayed near the base and one that went farther.
PAIRS = {"Q1": (NEAR, ("adamw", 3e-4)), "Q2": (NEAR, ("adamw", 2e-4))}
# Part G scaled the near end point. Here the two farther ones are scaled.
SCALED = CELLS[1:]
ALPHAS = ed.ALPHAS
HOSTS = ("N", "F")
GROUPS = ed.GROUPS
SMOKE = ("end-adamw-lr1e-4", "scale-adamw-lr3e-4-a0.5", "plant-Q1-hostN-d1.mlp", "plant-Q2-hostF-all")


def tag(cell):
    return f"{cell[0]}-lr{TAG[cell[1]]}"


def states():
    """Every state of one order and mirror, in the order of the work: name -> recipe."""
    out = {}
    for cell in CELLS:
        out["end-" + tag(cell)] = dict(kind="end", cell=list(cell))
    for cell in SCALED:
        for alpha in ALPHAS:
            if alpha != 1:
                out[f"scale-{tag(cell)}-a{alpha:g}"] = dict(kind="scale", cell=list(cell), alpha=alpha)
    for pair in PAIRS:
        for group in GROUPS:
            for host in HOSTS:
                out[f"plant-{pair}-host{host}-{group}"] = dict(kind="plant", pair=pair, host=host, group=group)
    return out


def needs(recipe):
    """The cells whose end points a recipe reads."""
    return [tuple(recipe["cell"])] if "cell" in recipe else list(PAIRS[recipe["pair"]])


def sides(recipe, ends):
    """Host and donor of a transplant."""
    near, far = (ends[c] for c in PAIRS[recipe["pair"]])
    return {"N": (near, far), "F": (far, near)}[recipe["host"]]


def build(recipe, base, ends, groups):
    """The state dictionary of one recipe. ``ends`` maps a cell to its kept state dictionary.

    The unedited and the scaled states are those of part G. Tensors that an edit leaves alone are
    shared with the end point they come from, never copied.
    """
    if recipe["kind"] in ("end", "scale"):
        return ed.build(recipe, base, ends, groups)
    if recipe["kind"] != "plant":
        raise ValueError("Unknown recipe " + str(recipe))
    host, donor = sides(recipe, ends)
    out = dict(host)
    for n in groups[recipe["group"]]:
        out[n] = donor[n]
    return out


def audit(recipe, state, base, ends, groups):
    """Check a built state against its definition. Returns the distance of every hidden matrix from the base."""
    import torch
    if recipe["kind"] in ("end", "scale"):
        return ed.audit(recipe, state, base, ends, groups)
    if recipe["kind"] != "plant":
        raise ValueError("Unknown recipe " + str(recipe))
    hidden = groups["all"]
    if set(state) != set(base) or any(state[k].shape != base[k].shape or state[k].dtype != base[k].dtype for k in base):
        raise ValueError("A state does not have the parameters of the base")
    far = ed.moved(state, base, hidden)
    host, donor = sides(recipe, ends)
    inside = set(groups[recipe["group"]])
    if (not all(state[k] is (donor if k in inside else host)[k] for k in state)
            or not all(math.isfinite(x) for x in far) or any(not torch.isfinite(state[n]).all() for n in hidden)):
        raise ValueError("A built state does not match its recipe: " + str(recipe))
    return far


def units(source):
    """The order and mirror cells of part F: name -> (rotation, seed, mirror, run key of every edited cell)."""
    out = {}
    for key, e in source["jobs"].items():
        cell = (e["arm"], e["lr"])
        if cell in CELLS:
            name = f"k{e['rotation']}-s{e['seed']}-m{e['mirror']}"
            out.setdefault(name, dict(rotation=e["rotation"], seed=e["seed"], mirror=e["mirror"], runs={}))["runs"][tag(cell)] = key
    if len(out) != 4 or any(sorted(u["runs"]) != sorted(map(tag, CELLS)) for u in out.values()):
        raise ValueError("Expected the three AdamW cells in four order and mirror cells of part F")
    return dict(sorted(out.items()))


def build_plan(r, t):
    source = ch.run.load(r / "plan.json")
    inputs = ch.run.load(r / "input_plan.json")
    training = ch.tt.checked(t)
    if (source["experiment"] != SOURCE or D(inputs) != sym.INPUT_PLAN
            or D(inputs["spec"]) != D(ch.specification(training))):
        raise ValueError("Not the rate ladder, or the frozen 300M recipe or instrumentation changed")
    recipes = states()
    if len(recipes) != 69 or sum(v["kind"] == "plant" for v in recipes.values()) != 60:
        raise ValueError("Expected 69 states for an order and mirror")
    return dict(schema=1, experiment=VERSION, source=D(source), units=units(source), states=recipes,
                panels=source["panels"], alphas=list(ALPHAS), cells=[list(c) for c in CELLS],
                scaled=[list(c) for c in SCALED], pairs={k: [list(c) for c in v] for k, v in PAIRS.items()},
                groups=list(GROUPS), depth="layers in four blocks of eight, by the layer index of the matrix name",
                code={n: probes.sha(HERE / (n + ".py")) for n in ("ch_edit_adamw", "ch_edit")},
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


def load_unit(r, plan, name, start, groups):
    ends, shas, stored = {}, {}, {}
    for cell in CELLS:
        key = plan["units"][name]["runs"][tag(cell)]
        ends[cell], shas[tag(cell)], stored[tag(cell)] = ed.load_end(r, plan, key, start, groups["all"])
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
            far = ed.distance(audit(recipe, state, start, ends, groups), groups)
            loss, transfer, gridout = ed.evaluate(reader, rtok, state, panel, grid, unit["mirror"])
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
    name = next((n for n in plan["units"] if ed.ready(r, plan, n)), None)
    if name is None:
        raise ValueError("No order and mirror of part F has its three AdamW end points")
    reader, rtok, start = ed.stage(training, device)
    groups = ed.members(start)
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
            if not ed.ready(r, plan, name):
                print("NOT READY", name, flush=True)
                continue
            if reader is None:
                reader, rtok, start = ed.stage(training, device)
                groups = ed.members(start)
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
    t, r, c = (Path(os.environ[n]).resolve() for n in ("T", "R", "I"))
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
            print(name, "ready" if ed.ready(r, plan, name) else "an end point of part F is missing", "states", have, "/",
                  len(plan["states"]), "complete" if (c / "runs" / name / "done.json").exists() else "")


if __name__ == "__main__":
    main()
