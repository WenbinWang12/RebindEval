"""Assemble scripts/rr_rolewise_4scale_20261205 on the OSU volume. Run once; refuses if the directory exists.

The stack is the 1-pass scale-study stack of the E1X4 4-scale extension with two files taken from elsewhere, each
byte-identical to an already registered file, and four new tools that train nothing:

  from scripts/rr_e1x4_4scale_20261205            train_surface.py, surface_symbols.py, worker_e1.py, run_e1.py,
                                                  smoke_summary_e1.py, reuse/*.py
  from scripts/rr_rolewise_20261202               surface_contract.py   (PROTOCOL "RR-rolewise-v1"; the 130M campaign's)
  from scripts/rr_e1x4_4scale_20261205_e1long     surface_eval_scale_opfix.py   (takes the protocol from the stack's
                                                  contract instead of a literal; the base stack's copy hard-codes E1)
  new, from --tools                               prepare_rolewise_4scale.py, gate_rolewise_4scale.py,
                                                  rolewise_smoke_check.py, prune_complete_cells.py

TRAINER_CODE_SHA256.json is the base stack's with the surface_contract.py entry updated and the provenance appended,
so the trainer's start-up self-check verifies the role-wise contract. RUNTIME_PROVENANCE.json records every file.
"""
import argparse
import datetime
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path("/research/nfs_liu_1736/wang.21020/Muon_reasoning")
BASE = ROOT / "scripts/rr_e1x4_4scale_20261205"
EVAL = ROOT / "scripts/rr_e1x4_4scale_20261205_e1long"
RW130 = ROOT / "scripts/rr_rolewise_20261202"
DST = ROOT / "scripts/rr_rolewise_4scale_20261205"
FROM_BASE = ("train_surface.py", "surface_symbols.py", "worker_e1.py", "run_e1.py", "smoke_summary_e1.py",
             "reuse/optim.py", "reuse/optim_e4c.py", "reuse/fantastic_loader.py", "reuse/protocol.py")
NEW = ("prepare_rolewise_4scale.py", "gate_rolewise_4scale.py", "rolewise_smoke_check.py", "prune_complete_cells.py")


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tools", type=Path, required=True, help="directory holding the four new tools")
    args = ap.parse_args()
    if DST.exists():
        raise FileExistsError(DST)
    # what is being relied on, checked before anything is written
    assert sha(BASE / "surface_contract.py") == sha(ROOT / "scripts/rr_surface_v4_e1s_20261021/surface_contract.py")
    assert sha(RW130 / "surface_contract.py") == "a6fc24b3577d25da762c8b5609252e073a027c1e7f06638bf1ce38c9591fdd80"
    assert sha(EVAL / "surface_eval_scale_opfix.py") == "b2c9f67bc24d7484e38dbacec7948c8d238d605b510e69cd199855e643aa2dd7"
    for name in FROM_BASE:
        assert sha(BASE / name) == sha(EVAL / name), "base and e1long stacks disagree on %s" % name
    base_manifest = json.loads((BASE / "TRAINER_CODE_SHA256.json").read_text())
    for rel, want in base_manifest["files"].items():
        assert sha(BASE / rel) == want, rel

    (DST / "reuse").mkdir(parents=True)
    files = []

    def take(src, rel, note):
        shutil.copyfile(src, DST / rel)
        assert sha(DST / rel) == sha(src)
        files.append({"path": rel, "source": str(src), "sha256": sha(src), "note": note})

    for name in FROM_BASE:
        take(BASE / name, name, "byte-identical to the 1-pass scale-study stack")
    take(RW130 / "surface_contract.py", "surface_contract.py",
         "the registered role-wise contract of the 130M campaign; differs from the E1 contract in the PROTOCOL "
         "constant and the message that quotes it")
    take(EVAL / "surface_eval_scale_opfix.py", "surface_eval_scale_opfix.py",
         "the E1X4 budget stacks' evaluator, which imports PROTOCOL from the stack's own surface_contract.py")
    for name in NEW:
        take(args.tools / name, name, "new for this extension; registers, gates, checks or prunes, trains nothing")

    old, new = base_manifest["files"]["surface_contract.py"], sha(DST / "surface_contract.py")
    manifest = dict(base_manifest)
    manifest["files"] = dict(base_manifest["files"], **{"surface_contract.py": new})
    manifest["base"] = base_manifest.get("base", "") + (
        " Role-wise variant: surface_contract.py replaced (%s... -> %s...) by the registered %s, byte-identical; "
        "every other listed file unchanged." % (old[:16], new[:16], RW130 / "surface_contract.py"))
    manifest["rolewise_contract"] = {"source": str(RW130 / "surface_contract.py"), "sha256": new}
    (DST / "TRAINER_CODE_SHA256.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for rel, want in manifest["files"].items():
        assert sha(DST / rel) == want, rel

    provenance = {
        "derived_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "derived_dir": str(DST),
        "why": "The role-wise arm at 300M, 520M and 1.2B needs the scale-study trainer (tf32, microbatches, "
               "RR-surface-v5-SCALE) and the role-wise data contract (RR-rolewise-v1). Neither registered stack has "
               "both: the 130M role-wise runtime is the fp32 one-pass E1s runtime, and the scale-study stack binds "
               "the E1 protocol string. This directory combines registered files; no trainer, launcher, worker or "
               "scoring code is edited.",
        "files": files,
        "trainer_code_manifest": {"path": "TRAINER_CODE_SHA256.json", "sha256": sha(DST / "TRAINER_CODE_SHA256.json"),
                                  "surface_contract_entry": {"was": old, "now": new}},
    }
    (DST / "RUNTIME_PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"built": str(DST), "files": len(files) + 2,
                      "contract": new[:16], "evaluator": sha(DST / "surface_eval_scale_opfix.py")[:16],
                      "trainer": sha(DST / "train_surface.py")[:16]}))


if __name__ == "__main__":
    main()
