"""Create an E4F code directory from a frozen scale-study code directory (2026-11-21).

  make_e4f_code.py --base <scale-study code dir> --out <new dir>

Copies every .py/.sh/.json file of the base directory (and reuse/) and changes exactly one file, train_surface.py:
the option --muon-components, which so far accepts all, qk, vo_ffn, vo, ffn, also accepts the E4F arms
q, k, v, o, attn, gate, up, down, attn_down, gate_up, ffn_every3, even_layers. Nothing else in the trainer changes;
for the five existing values the Muon / AdamW split of the hidden matrices is the same list in the same order
(checked by e4f_shares.py). Each replacement below must match exactly once, otherwise nothing is written.
A new TRAINER_CODE_SHA256.json lists the same files as the base manifest with their hashes in the new directory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

OLD_TABLE = '''MUON_COMPONENT_SUFFIXES = {
    "qk": ("self_attn.q_proj.weight", "self_attn.k_proj.weight"),
    "vo_ffn": ("self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight",
               "mlp.up_proj.weight", "mlp.down_proj.weight"),
    "vo": ("self_attn.v_proj.weight", "self_attn.o_proj.weight"),
    "ffn": ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"),
}
'''
NEW_TABLE = '''_ATTN_SUFFIXES = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                  "self_attn.o_proj.weight")
_FFN_SUFFIXES = ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
MUON_COMPONENT_SUFFIXES = {
    "qk": ("self_attn.q_proj.weight", "self_attn.k_proj.weight"),
    "vo_ffn": ("self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight",
               "mlp.up_proj.weight", "mlp.down_proj.weight"),
    "vo": ("self_attn.v_proj.weight", "self_attn.o_proj.weight"),
    "ffn": ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"),
    # E4F (2026-11-21): single matrices, equal-share groups and two layer subsets. The four entries above are
    # unchanged, and for them muon_component_selected() is the former name.endswith(...) test.
    "q": ("self_attn.q_proj.weight",), "k": ("self_attn.k_proj.weight",),
    "v": ("self_attn.v_proj.weight",), "o": ("self_attn.o_proj.weight",),
    "attn": _ATTN_SUFFIXES,
    "gate": ("mlp.gate_proj.weight",), "up": ("mlp.up_proj.weight",), "down": ("mlp.down_proj.weight",),
    "attn_down": _ATTN_SUFFIXES + ("mlp.down_proj.weight",),
    "gate_up": ("mlp.gate_proj.weight", "mlp.up_proj.weight"),
    "ffn_every3": _FFN_SUFFIXES,                     # MLP matrices of layers 0, 3, 6, ...
    "even_layers": _ATTN_SUFFIXES + _FFN_SUFFIXES,   # every hidden matrix of layers 0, 2, 4, ...
}
MUON_COMPONENT_LAYER_STEP = {"ffn_every3": 3, "even_layers": 2}


def muon_component_selected(name: str, components: str) -> bool:
    """True if the hidden matrix `name` (model.layers.<L>.<suffix>) is updated by Muon under `components`."""
    if not name.endswith(MUON_COMPONENT_SUFFIXES[components]):
        return False
    step = MUON_COMPONENT_LAYER_STEP.get(components)
    return step is None or int(name.split(".")[2]) % step == 0
'''
OLD_SPLIT = '''        keep = MUON_COMPONENT_SUFFIXES[cfg.muon_components]
        muon_part = [p for p in hidden if names[id(p)].endswith(keep)]
        adamw_part = [p for p in hidden if not names[id(p)].endswith(keep)]
'''
NEW_SPLIT = '''        muon_part = [p for p in hidden if muon_component_selected(names[id(p)], cfg.muon_components)]
        adamw_part = [p for p in hidden if not muon_component_selected(names[id(p)], cfg.muon_components)]
'''
OLD_CHOICES = 'p.add_argument("--muon-components", choices=("all", "qk", "vo_ffn", "vo", "ffn"), default="all")'
NEW_CHOICES = 'p.add_argument("--muon-components", choices=("all", *MUON_COMPONENT_SUFFIXES), default="all")'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    base_manifest = json.loads((a.base / "TRAINER_CODE_SHA256.json").read_text())
    for name, value in base_manifest["files"].items():
        if sha(a.base / name) != value:
            raise SystemExit(f"base directory does not match its own manifest: {name}")
    text = (a.base / "train_surface.py").read_text(encoding="utf-8")
    for old, new in ((OLD_TABLE, NEW_TABLE), (OLD_SPLIT, NEW_SPLIT), (OLD_CHOICES, NEW_CHOICES)):
        if text.count(old) != 1:
            raise SystemExit("a patch anchor does not occur exactly once; nothing written")
        text = text.replace(old, new)
    a.out.mkdir(parents=True)
    (a.out / "reuse").mkdir()
    copied = []
    for p in sorted(a.base.iterdir()) + sorted((a.base / "reuse").iterdir()):
        if p.is_file() and p.suffix in (".py", ".sh") and p.name != "train_surface.py":
            shutil.copyfile(p, a.out / p.relative_to(a.base))
            copied.append(str(p.relative_to(a.base)))
    (a.out / "train_surface.py").write_text(text, encoding="utf-8")
    files = {name: sha(a.out / name) for name in base_manifest["files"]}
    changed = sorted(n for n, v in files.items() if v != base_manifest["files"][n])
    assert changed == ["train_surface.py"], changed
    manifest = {"protocol": base_manifest["protocol"],
                "base": "E4F (2026-11-21): the trainer of " + a.base.name + " (train_surface.py sha256 "
                        + base_manifest["files"]["train_surface.py"] + ") with one change: --muon-components also accepts "
                        "q, k, v, o, attn, gate, up, down, attn_down, gate_up, ffn_every3, even_layers. Every other "
                        "listed file is byte-identical to that directory. Base manifest sha256 "
                        + sha(a.base / "TRAINER_CODE_SHA256.json") + ".",
                "files": files}
    (a.out / "TRAINER_CODE_SHA256.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"out": a.out.name, "copied_unchanged": len(copied), "changed": changed,
                      "train_surface_sha256": files["train_surface.py"],
                      "manifest_sha256": sha(a.out / "TRAINER_CODE_SHA256.json")}))


if __name__ == "__main__":
    main()
