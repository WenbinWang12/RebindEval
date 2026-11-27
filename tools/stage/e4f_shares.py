"""E4F: share of the hidden-matrix parameters that Muon updates under each component arm, per model scale.

  e4f_shares.py --code <E4F code dir> --base-code <scale-study code dir> --model SIZE=DIR [--model ...] [--out FILE]

Reads the tensor names and shapes from the header of each model's model.safetensors (no weights are loaded), applies
the selection function of the E4F trainer (muon_component_selected in train_surface.py, loaded from its source text)
and prints, for the 18 arms, Muon parameters / hidden parameters. Checks:
  * q, k, v, o = 1/16 each; gate, up, down = 1/4 each; ffn_every3 = 11/32 * 3/4 = 0.2578; the other arms as listed;
  * for qk, vo, ffn, vo_ffn the selected matrices are exactly those of the scale-study trainer's rule
    name.endswith(MUON_COMPONENT_SUFFIXES[arm]), in the same order.
Exit code 1 if any check fails.
"""
import argparse
import ast
import json
from pathlib import Path
import struct
import sys

ARMS = ("none", "q", "k", "v", "o", "qk", "vo", "attn", "gate", "up", "down", "ffn_every3", "even_layers",
        "attn_down", "gate_up", "ffn", "vo_ffn", "all")
EXPECTED = {"none": 0.0, "q": 1 / 16, "k": 1 / 16, "v": 1 / 16, "o": 1 / 16, "qk": 1 / 8, "vo": 1 / 8, "attn": 1 / 4,
            "gate": 1 / 4, "up": 1 / 4, "down": 1 / 4, "ffn_every3": 11 / 32 * 3 / 4, "even_layers": 1 / 2,
            "attn_down": 1 / 2, "gate_up": 1 / 2, "ffn": 3 / 4, "vo_ffn": 7 / 8, "all": 1.0}
HIDDEN = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
          "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")


def component_namespace(trainer: Path):
    """Evaluate only the component table and selection function of a trainer file."""
    tree = ast.parse(trainer.read_text(encoding="utf-8"))
    wanted = {"_ATTN_SUFFIXES", "_FFN_SUFFIXES", "MUON_COMPONENT_SUFFIXES", "MUON_COMPONENT_LAYER_STEP"}
    body = [n for n in tree.body
            if (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in wanted for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name == "muon_component_selected")]
    ns = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(trainer), "exec"), ns)
    return ns


def hidden_matrices(model_dir: Path):
    with (model_dir / "model.safetensors").open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    rows = [(name, meta["shape"]) for name, meta in header.items()
            if name != "__metadata__" and name.startswith("model.layers.") and name.endswith(HIDDEN)]
    rows.sort(key=lambda r: (int(r[0].split(".")[2]), HIDDEN.index(next(s for s in HIDDEN if r[0].endswith(s)))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--base-code", type=Path, required=True)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    new, old = component_namespace(a.code / "train_surface.py"), component_namespace(a.base_code / "train_surface.py")
    assert "muon_component_selected" in new and "muon_component_selected" not in old
    selected = new["muon_component_selected"]
    ok, table = True, {}
    for item in a.model:
        size, path = item.split("=", 1)
        rows = hidden_matrices(Path(path))
        layers = 1 + max(int(n.split(".")[2]) for n, _ in rows)
        total = sum(s[0] * s[1] for _, s in rows)
        assert len(rows) == 7 * layers, (size, len(rows))
        table[size] = {"layers": layers, "hidden_matrices": len(rows), "hidden_parameters": total,
                       "shape_q": rows[0][1], "shape_gate": rows[4][1], "arms": {}}
        for arm in ARMS:
            if arm == "none":
                names = []
            elif arm == "all":
                names = [n for n, _ in rows]
            else:
                names = [n for n, _ in rows if selected(n, arm)]
            if arm in old["MUON_COMPONENT_SUFFIXES"]:
                former = [n for n, _ in rows if n.endswith(old["MUON_COMPONENT_SUFFIXES"][arm])]
                if former != names:
                    ok = False
                    print(f"MISMATCH with the scale-study rule: {size} {arm}")
            muon = sum(s[0] * s[1] for n, s in rows if n in set(names))
            share = muon / total
            good = abs(share - EXPECTED[arm]) < 1e-12
            ok &= good
            table[size]["arms"][arm] = {"muon_matrices": len(names), "muon_parameters": muon, "share": share,
                                        "expected": EXPECTED[arm], "match": good}
    sizes = list(table)
    print("arm           " + "".join(f"{s:>10}" for s in sizes) + "   expected  matrices(" + sizes[0] + ")")
    for arm in ARMS:
        print(f"{arm:<14}" + "".join(f"{table[s]['arms'][arm]['share']:>10.4f}" for s in sizes)
              + f"   {EXPECTED[arm]:.4f}    {table[sizes[0]]['arms'][arm]['muon_matrices']}")
    for s in sizes:
        t = table[s]
        print(f"{s}: {t['layers']} layers, {t['hidden_matrices']} hidden matrices, {t['hidden_parameters']} hidden parameters, "
              f"q {t['shape_q']}, gate {t['shape_gate']}")
    print("all shares equal the expected values and the four existing arms select the same matrices:" , ok)
    if a.out:
        a.out.write_text(json.dumps({"check_passed": ok, "sizes": table}, indent=1) + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
