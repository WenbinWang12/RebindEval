"""Rebuild the frozen inputs of the 2026-12-29 follow-ups on a machine that holds no earlier run.

    Q=NEW_DIR T=NEW_DIR S=NEW_DIR python -m tools.order_followup.ch_bootstrap

The trainers read three roots: the archive Q (generated VarTrace, the mixed plan and the training
receipts), the 20-order registration T and the 300M switch root S (input plan, grid and transfer
panels). This module writes all three from this repository and the pinned base checkpoint, and
checks every item against a digest registered by the original runs. Nothing is trained and no
earlier weight is needed. See FOLLOWUP_20261229.md. Needs PyTorch and transformers, no GPU.

On a machine that already holds the original roots, use them and do not run this.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from . import ch_run as ch, ch_symmetric as sym, mixed_data, probes

D = ch.D
HERE = Path(__file__).resolve().parent
REGISTERED = HERE / "registered_20261229"
# From the receipts of the eight original mixed runs: digest of the token encodings of the 6,784
# distinct training rows and the supervised tokens of one pass, by (rotation, mirror). Both
# optimizers of a cell trained on the same encodings.
REFERENCE = {
    (0, 0): ("e6a4d874e194333a97d637d590bf71e8569d162b741d7cc181a152a7efa36e16", 2972872),
    (0, 1): ("6699bcca310802d259110be8fd05c7ca98aaf37d40b8da7e170baf26509e76a5", 2962904),
    (2, 0): ("bedc6cba55ea1d2693e662352df9af3bfc7a30a26dccbe013238597e2529459e", 2912448),
    (2, 1): ("fd25bd187844d0f896c23952936c5ab5b7803bfe171f98148bda5097d57afda1", 2914640),
}
NOTE = ("Reference values registered in ch_bootstrap.py. No weights were trained for this file. "
        "The trainers read encoding_sha256 and target_tokens only.")


def place(dst, obj):
    """Write a registered object, or check that the file already there holds the same one."""
    if dst.exists():
        if D(ch.run.load(dst)) != D(obj):
            raise ValueError("A different file is already at " + str(dst))
        return False
    ch.run.save(dst, obj)
    return True


def registration(t):
    """The 20-order registration and the input plan of the 300M switch, as registered."""
    training = ch.run.load(REGISTERED / "training.json")
    place(t / "training.json", training)
    training = ch.tt.checked(t)
    inputs = ch.run.load(REGISTERED / "input_plan.json")
    if D(inputs) != sym.INPUT_PLAN or D(inputs["spec"]) != D(ch.specification(training)):
        raise ValueError("Registered inputs do not match this code")
    return training, inputs


def archive(q, training):
    """Generated VarTrace and the mixed plan, in the layout of the original archive."""
    data = q / "order/vt"
    if not data.exists():
        data.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(probes.VT / "vt_generate.py"), "--out", str(data)], check=True)
    plan = ch.mixed.protocol()
    plan["panels"] = {}
    for block in probes.SCHEDULES:
        for mirror in range(2):
            *_, audit = mixed_data.build(data, block, mirror)
            plan["panels"][f"{block}-m{mirror}"] = audit
    if D(plan) != training["origin"]:
        raise ValueError("Regenerated mixed plan differs from the one the 20 orders were registered on")
    place(q / "mixed/mixed/plan.json", plan)
    return data


def references(q, training, folder):
    """Encode the training rows as the trainer does and check them against the original receipts."""
    sys.path.insert(0, str(probes.VT))
    import train_surface as tr
    if Path(tr.__file__).resolve() != (probes.VT / "train_surface.py").resolve():
        raise ValueError("Unregistered trainer")
    tok = tr._load_tokenizer(folder)
    for (k, m), (digest, tokens) in REFERENCE.items():
        exp = dict(rotation=k, mirror=m, seed=ch.tt.SEEDS[k // 2], arm="adamw")
        rows, ids = ch.curriculum(q, training, exp)
        encoded = {}
        for rid in sorted(set(ids)):
            item = tr.encode_example(rows[rid], tok, max_context=2048, max_prompt_tokens=1024, max_target_tokens=768)
            encoded[rid] = {x: item[x] for x in ("input_ids", "labels")}
        total = sum(sum(x != -100 for x in encoded[i]["labels"][1:]) for i in ids)
        if len(ids) != 43648 or D(encoded) != digest or total != tokens:
            raise ValueError(f"Token encodings of k{k} m{m} differ from the original runs")
        for arm in ch.mixed.LR:
            dst = q / f"mixed/mixed/runs/k{k}-o22-m{m}-{arm}/trained.json"
            if dst.exists():
                old = ch.run.load(dst)
                if old["encoding_sha256"] != digest or old["target_tokens"] != tokens:
                    raise ValueError("A different receipt is already at " + str(dst))
            else:
                ch.run.save(dst, dict(encoding_sha256=digest, target_tokens=tokens, steps=682, job=f"k{k}-o22-m{m}-{arm}",
                                      weights_sha256=None, note=NOTE))
        print("encodings", f"k{k}-m{m}", len(encoded), "rows", total, "tokens, as in the original receipts", flush=True)


def instruments(q, s, training, inputs, data, folder):
    """The grid and the eight transfer panels of the 300M switch, rebuilt and checked."""
    from tokenizers import Tokenizer
    place(s / "input_plan.json", inputs)
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    if not (s / "grid.json.gz").exists():
        grid = ch.ch_grid.build(probes.load(data, "k0-o22"), tok, per_family=16)
        if D(grid) != inputs["grid"]:
            raise ValueError("Rebuilt grid differs from the registered one")
        ch.run.save(s / "grid.json.gz", grid)
    print("grid", len(ch.get_panel(s, inputs, "grid")["rows"]), "rows", inputs["grid"], flush=True)
    for key, exp in inputs["spec"]["B"].items():
        if exp["arm"] != "adamw":
            continue
        stem = key.rsplit("-", 1)[0]
        if not (s / "panels" / (stem + ".json.gz")).exists():
            rows, ids = ch.curriculum(q, training, exp)
            panel = ch.ch_transfer.panel(q, exp["rotation"], exp["mirror"], rows, ids, seen_by=sym.HALF)
            if D(panel) != inputs["transfer"][stem]:
                raise ValueError("Rebuilt transfer panel differs from the registered one " + stem)
            ch.run.save(s / "panels" / (stem + ".json.gz"), panel)
        panel = ch.get_panel(s, inputs, "transfer", stem)
        print("panel", stem, len(panel["transfer"]), len(panel["monitor"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    q, t, s = (Path(os.environ[n]).resolve() for n in ("Q", "T", "S"))
    if len({q, t, s}) != 3:
        raise ValueError("Q, T and S must be three different directories")
    for path in (q, t, s):
        path.mkdir(parents=True, exist_ok=True)
    training, inputs = registration(t)
    data = archive(q, training)
    folder, receipt = ch.sources.stage(ch.mixed.GROUP, "base")
    if receipt != training["base"] or ch.sources.sha(folder / "tokenizer.json") != ch.run.TOKENIZER:
        raise ValueError("Base checkpoint or tokenizer differs from the registered one")
    references(q, training, folder)
    instruments(q, s, training, inputs, data, folder)
    free = shutil.disk_usage(q).free / 2 ** 30
    print("BOOTSTRAP VERIFIED", "training", D(training), "input plan", D(inputs), f"free {free:.0f} GiB", flush=True)


if __name__ == "__main__":
    main()
