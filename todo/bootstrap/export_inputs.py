"""Export byte-preserving bootstrap inputs. Never edits serving-host files.

No weights, credentials, worker state or live E4F component campaigns are exported.
The archive is PRIVATE transfer material, not a public result package.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from datetime import datetime, timezone


SCRIPTS = [
    "rr_e4f_igsm_20261121", "rr_e4f_vartrace_20261121",
    "rr_e4f_stage_tools_20261121", "rr_surface_v5_scale_20261024",
    "rr_vartrace_passes_stage_tools_20261121", "rr_vartrace_v1_20261024",
    "rr_vartrace_rescore_20261025", "rr_surface_v4_e1s_20261021",
    "rr_surface_v3_20261021", "rr_surface_v1_20261020",
    "reeval_v2_20261020", "review_eval_20261020",
]
TEMPLATES = [
    "reports/RR_SURFACE_V5_SCALE_20261024/1.2b/e1/CAMPAIGN.json",
    "reports/RR_VARTRACE_V1_20261024/1.2b/e1/CAMPAIGN.json",
]
ALIASES = [
    "/research/nfs_liu_1736/wang.21020/Muon_reasoning",
    "/home/wenbin/Muon_reasoning", "/WUrbane/Muon/Muon_reasoning",
    "/root/work/R",
]
# BuilderV2 -> JointSurfaceBuilder -> SurfaceProblemBuilder reads these during
# evaluation, although the old campaign data_files list omitted them. The first
# four hashes are independently bound by rr_surface_v1/manifest.json provenance.
# No frozen digest of the native pool is available here: export its original
# bytes and bind their digest in INPUT_MANIFEST.json + archive readback instead.
RUNTIME_DATA = {
    "data/rr_formal_v5/dev.jsonl": "3c9b36f847311d5dd2659c8c0f43811a0e842d92388883357047bd650fb243f4",
    "data/rr_formal_v5/runner_v1/dev.jsonl": "79d419bf34801589c2e61a005d926df0d7d398c3dc2e1faf9415171aa531d658",
    "data/rr_formal_v5/train.jsonl": "bdbfa41e90b965db62e2e4c58db81a5c7c2e892f850bb68aec5bc3297638fbc1",
    "data/rr_formal_v5/runner_v1/train_pool.jsonl": "a7ab3fe291a46d35d612dad291d9be88255315bd2f881a55fc064fce3029a801",
    "data/native80k/pool.jsonl": None,
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def export(root, out, profile, overlay=None):
    root = root.resolve()
    overlay = overlay.resolve() if overlay else None
    out.mkdir(parents=True, exist_ok=False)
    selected = {}
    missing = []
    checks = []
    aliases = sorted({str(root), *ALIASES, *([str(overlay)] if overlay else [])}, key=len, reverse=True)

    def relative(value):
        path = Path(value)
        if not path.is_absolute():
            rel = path
        else:
            rel = None
            for alias in aliases:
                try:
                    rel = path.relative_to(alias)
                    break
                except ValueError:
                    pass
            if rel is None:
                raise ValueError(f"Unmapped dependency: {path}")
        if ".." in rel.parts:
            raise ValueError(f"Unsafe dependency: {value}")
        return rel

    def add(value, required=True):
        rel = relative(value)
        path = overlay / rel if overlay and (overlay / rel).exists() else root / rel
        if not path.exists():
            if required:
                missing.append(rel.as_posix())
            return
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file():
                    add(child)
            return
        # Explicitly omit caches, repo-local configuration, and credential files.
        # iGSM's object database/HEAD/index are retained for commit + clean checks.
        if any(x in rel.parts for x in ("__pycache__", ".cache", "hooks", "logs")):
            return
        if ".git" in rel.parts and path.name == "config":
            return
        if path.suffix in (".pyc", ".pt", ".safetensors", ".pem", ".key"):
            return
        if path.name.startswith(".env") or any(x in path.name.lower() for x in ("credential", "api_key", "secret", "token.txt")):
            raise ValueError(f"Unexpected sensitive file in allowlist: {rel}")
        if not path.resolve().is_relative_to(root) and not (overlay and path.resolve().is_relative_to(overlay)):
            raise ValueError(f"Dependency escapes source root: {rel}")
        selected[rel.as_posix()] = path

    if profile != "igsm-runtime-support":
        for directory in SCRIPTS:
            add("scripts/" + directory)
        for directory in ("iGSM_legacy_a1ed1d0", "Muon_Rare_Composition_Pilot_v1", "data/rr_surface_v1"):
            add(directory)
    for relative_path, expected in RUNTIME_DATA.items():
        add(relative_path)
        source = selected.get(relative_path)
        if source is None:
            missing.append(relative_path)
        elif expected is not None:
            checks.append({"path": relative_path, "expected": expected, "actual": sha(source),
                           "basis": "frozen rr_surface_v1 manifest source_files_sha256"})
    if profile != "igsm-runtime-support":
        for filename in ("DESIGN_E4F.json", "REGISTRATION_E4F.json"):
            add("reports/RR_E4F_20261121/" + filename)
        for model in ("adamw_1.2b_4", "muon_1.2b_4"):
            add("models/" + model)  # skips weight files; keeps original model metadata
        add("reports/RR_SURFACE_V4_E1S_20261021/DATA_AUDIT.json")
        for p in sorted((root / "reports/RR_SURFACE_V4_E1S_20261021").glob("STOP_EQUIV_*.json")):
            add(p)

    if profile == "a100-support":
        for directory in ("rr_surface_v4_E1s", "rr_surface_v3_SC_o20261022", "rr_surface_v4_E1s_selection", "rr_vartrace_v1_E1"):
            add("data/" + directory)
    elif profile == "osu-complete":
        # The original VarTrace manifest embeds /root/work/R/data/rr_vartrace_v1_E1.
        # Preserve that original directory too; do not rewrite the manifest bytes.
        add("data/rr_vartrace_v1_E1")
        for template in TEMPLATES:
            add(template)
            campaign = read(root / template)
            add(Path(template).parent.parent / "decision")
            add(campaign["source_manifest_path"])
            add(campaign["data_root"])
            for entry in campaign["code_files"] + campaign["data_files"]:
                add(entry["path"])
                path = selected.get(relative(entry["path"]).as_posix(), root / relative(entry["path"]))
                actual = sha(path) if path.is_file() else None
                checks.append({"path": relative(entry["path"]).as_posix(),
                               "expected": entry["sha256"], "actual": actual})
            # Additional reports referenced by the frozen template, if any.
            for key, value in campaign.items():
                if key.endswith("_path") and isinstance(value, str) and Path(value).is_absolute():
                    if key != "gate_path":
                        add(value)

    if missing or any(c["actual"] != c["expected"] for c in checks):
        report = {"missing": sorted(set(missing)), "checks": checks}
        (out / "EXPORT_FAILED.json").write_text(json.dumps(report, indent=2) + "\n")
        raise ValueError(f"Incomplete source export; inspect {out / 'EXPORT_FAILED.json'}")
    inventory = [{"path": name, "bytes": path.stat().st_size, "sha256": sha(path),
                  "source_path": str(path), "from_recovery_overlay": bool(overlay and path.is_relative_to(overlay))}
                 for name, path in sorted(selected.items())]
    manifest = {"schema": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "profile": profile, "source_root": str(root), "files": inventory,
                "template_checks": checks, "includes_weights": False,
                "includes_target_component_registrations": False,
                "bootstrap_passed": False}
    manifest_path = out / "INPUT_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    archive = out / (profile + ".tar.gz")
    with tarfile.open(archive, "w:gz", compresslevel=1, dereference=True) as tf:
        tf.add(manifest_path, arcname="INPUT_MANIFEST.json")
        for name, path in sorted(selected.items()):
            tf.add(path, arcname="project/" + name, recursive=False)
    # Re-read every archived payload, rather than trusting successful tar creation.
    with tarfile.open(archive, "r:gz") as tf:
        for row in inventory:
            payload = tf.extractfile("project/" + row["path"])
            h = hashlib.sha256()
            size = 0
            for block in iter(lambda: payload.read(8 << 20), b""):
                h.update(block)
                size += len(block)
            if size != row["bytes"] or h.hexdigest() != row["sha256"]:
                raise ValueError(f"Archive mismatch: {row['path']}")
    receipt = {"archive": archive.name, "sha256": sha(archive),
               "archive_bytes": archive.stat().st_size, "files": len(inventory),
               "payload_bytes": sum(row["bytes"] for row in inventory),
               "archive_readback": "PASS", "bootstrap_passed": False}
    (out / "RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="New private directory; must not already exist")
    ap.add_argument("--profile", choices=("a100-support", "osu-complete", "igsm-runtime-support"), required=True)
    ap.add_argument("--overlay", type=Path, help="Separate recovery tree, never a live source edit; template hashes still enforced")
    args = ap.parse_args()
    export(args.root, args.out, args.profile, args.overlay)
