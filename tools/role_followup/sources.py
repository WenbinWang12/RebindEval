"""Frozen one-pass E4F exports. Never substitute the multipass checkpoints."""
import hashlib
import json
import os
from pathlib import Path

if __package__:
    from . import panel
else:
    import panel

HERE = Path(__file__).resolve().parent
BASES = HERE.parent / "math_cot_5pass" / "transfer_sources.json"
REVISIONS = {
    "130m": "ca0b7ac00556347e03d1aef7872f2ffad58ba956",
    "300m": "287662e660c9042c1b5d7117ed7d4d3327266531",
    "520m": "897dfe579d3cec832778e7af4aa00403eea6fcc0",
    "1.2b": "c7c2d771505b1a04118aca93f6efc7a6b81d0a44",
}
ARMS = {"none": "adamw", "all": "muon"}
POWERS = {"spectral_p0": 0., "spectral_p05": .5, "spectral_p1": 1.}
GROUPS = {f"{s['size']}-{s['pretrain']}": s for s in json.loads(BASES.read_bytes())["bases"]}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 23), b""):
            h.update(block)
    return h.hexdigest()


def arms(group):
    return list(ARMS) + ([] if GROUPS[group]["size"] == "1.2b" else list(POWERS))


def source(group, arm):
    b = GROUPS[group]
    if arm == "base":
        return b["repo"], b["revision"], ""
    if arm not in arms(group):
        raise ValueError(arm)
    return (f"WUrbane/vartrace-optimizer-arms-{b['size']}", REVISIONS[b["size"]],
            f"pretrain-{b['pretrain']}_arm-{arm}")


def verify_export(group, arm, e):
    b, c = GROUPS[group], e["cell"]
    checks = dict(status="exported", task="vartrace", experiment="E4F", arm=arm,
                  block="k0-o21", step=682, model_size=b["size"], base_repo=b["repo"],
                  base_revision="unknown" if b["size"] == "130m" else b["revision"],
                  base_files_sha256={k: v for k, v in b["sha256"].items() if k != "model.safetensors"})
    cell = dict(arm=arm, steps=682, schedule_total_steps=682, rotation=0, order_seed=20261021,
                schedule_sha256=panel.FILES[panel.SCHEDULE], source=b["pretrain"][0].upper(),
                optimizer=ARMS.get(arm, "spectral"))
    if arm in POWERS:
        cell.update(spectral_power=POWERS[arm], spectral_anneal_steps=0)
    else:
        cell.update(muon_share=float(arm == "all"))
    for obj, expected in [(e, checks), (c, cell)]:
        for k, v in expected.items():
            if obj.get(k) != v:
                raise ValueError(f"Wrong export {group}/{arm} {k}={obj.get(k)!r}")
    return {**e["base_files_sha256"], "model.safetensors": e["model_safetensors_sha256"]}


def download(group, arm, filename):
    from huggingface_hub import hf_hub_download
    repo, revision, sub = source(group, arm)
    return Path(hf_hub_download(repo, filename=filename, subfolder=sub or None, revision=revision))


def stage(group, arm):
    b = GROUPS[group]
    repo, rev, sub = source(group, arm)
    receipt = dict(repo=repo, revision=rev, subfolder=sub)
    local = None
    if arm == "base":
        hashes = b["sha256"]
        if os.environ.get("ROLE_BASE_ROOT"):
            local = Path(os.environ["ROLE_BASE_ROOT"]) / f"base_{b['size']}_{b['pretrain']}"
    else:
        exp = json.loads(download(group, arm, "EXPORT.json").read_bytes())
        hashes = verify_export(group, arm, exp)
        receipt.update(base_revision=exp["base_revision"], cell=exp["cell"])
    folder = None
    for name, digest in hashes.items():
        path = local / name if local is not None else download(group, arm, name)
        if (folder is not None and path.parent != folder) or sha(path) != digest:
            raise ValueError(f"Checkpoint mismatch: {group}/{arm}/{name}")
        folder = path.parent
    return folder, dict(receipt, sha256=hashes)
