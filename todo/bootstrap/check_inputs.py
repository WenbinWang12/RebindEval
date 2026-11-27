"""Read-only checks of frozen templates, their sources and runtime dependencies.

Run after installing the original path aliases. PASS is not a smoke, a GPU
reservation, an OSU queue release or permission to start a chain.
"""
import argparse
import hashlib
import json
from pathlib import Path


# Frozen surface-v1 provenance binds the first four bytestrings. The native pool
# has no known digest in that manifest; require the original file and report its
# actual digest so it can be compared with the source transfer receipt.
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


def snapshot(path):
    path = Path(path)
    weights = sorted(path.glob("*.safetensors"))
    names = {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
             "added_tokens.json", "vocab.json", "merges.txt", "tokenizer.model"}
    tokenizers = sorted(p for p in path.iterdir() if p.name in names and p.is_file())
    if not weights or not tokenizers:
        raise ValueError(f"Incomplete model: {path}")

    def aggregate(paths):
        h = hashlib.sha256()
        for p in paths:
            h.update(p.name.encode("utf-8") + b"\0" + sha(p).encode("ascii") + b"\n")
        return h.hexdigest()

    return {"weights_sha256": aggregate(weights), "config_sha256": sha(path / "config.json"),
            "tokenizer_sha256": aggregate(tokenizers), "weights_files": [p.name for p in weights],
            "tokenizer_files": [p.name for p in tokenizers], "file_count": 1 + len(weights) + len(tokenizers)}


def check(root, check_tokenizer=False):
    result = {"status": "PASS", "templates": {}, "problems": [], "bootstrap_passed": False,
              "scope": "Frozen inputs only; smoke, source queue release and retention not tested"}
    source_cache = {}
    result["runtime_data"] = []
    for relative, expected in RUNTIME_DATA.items():
        path = root / relative
        actual = sha(path) if path.is_file() else None
        result["runtime_data"].append({"path": relative, "expected_sha256": expected,
                                      "actual_sha256": actual,
                                      "frozen_hash_available": expected is not None})
        if actual is None:
            result["problems"].append("Runtime source data missing: " + relative)
        elif expected is not None and actual != expected:
            result["problems"].append("Runtime source data changed: " + relative)
    for task, report in (("igsm", "RR_SURFACE_V5_SCALE_20261024"), ("vartrace", "RR_VARTRACE_V1_20261024")):
        cp = root / "reports" / report / "1.2b/e1/CAMPAIGN.json"
        info = {"code_files": 0, "data_files": 0, "sources_checked": 0}
        result["templates"][task] = info
        try:
            campaign = read(cp)
            info["campaign_sha256"] = sha(cp)
            for kind in ("code_files", "data_files"):
                for row in campaign[kind]:
                    p = Path(row["path"])
                    if not p.is_file() or sha(p) != row["sha256"]:
                        result["problems"].append(f"{task}: missing/changed {p}")
                    info[kind] += 1
            for label, source in read(campaign["source_manifest_path"])["sources"].items():
                if source["path"] not in source_cache:
                    source_cache[source["path"]] = snapshot(source["path"])
                if source_cache[source["path"]] != source["file_manifest"]:
                    result["problems"].append(f"{task}: source manifest differs: {label}")
                if source.get("weight_file_sha256") and sha(Path(source["path"]) / "model.safetensors") != source["weight_file_sha256"]:
                    result["problems"].append(f"{task}: raw weight hash differs: {label}")
                info["sources_checked"] += 1
            data = Path(campaign["data_root"])
            if task == "vartrace":
                audit = read(data / "DATA_AUDIT.json")
            else:
                # The imported OSU gate uses the campaign's OSU project root.
                # A100's /home/wenbin path is not a requirement of this bundle.
                report_root = Path(campaign["root"]) / "reports/RR_SURFACE_V4_E1S_20261021"
                audit = read(report_root / "DATA_AUDIT.json")
                stops = list(report_root.glob("STOP_EQUIV_*.json"))
                if not stops or any(read(p).get("status") != "pass" for p in stops):
                    result["problems"].append("igsm: stop-equivalence evidence missing or failed")
            if audit.get("status") != "pass" or audit.get("manifest_sha256") != sha(data / "manifest.json"):
                result["problems"].append(f"{task}: data audit differs")
            if check_tokenizer:
                # Evaluators override shell HF_HOME with campaign.root/cache/huggingface.
                from transformers import AutoTokenizer
                cache = Path(campaign["root"]) / "cache/huggingface/hub"
                tokenizer = AutoTokenizer.from_pretrained("gpt2", cache_dir=str(cache), local_files_only=True)
                info["offline_tokenizer_vocab"] = tokenizer.vocab_size
                if tokenizer.vocab_size != 50257:
                    result["problems"].append(f"{task}: unexpected GPT-2 tokenizer")
        except (OSError, ValueError, KeyError, ImportError) as exc:
            result["problems"].append(f"{task}: {exc}")
    for relative in ("scripts/reeval_v2_20261020/reeval_runner.py",
                     "scripts/rr_vartrace_passes_stage_tools_20261121/vtp_keep_export_spectra.py",
                     "scripts/rr_surface_v3_20261021/surface_compile_v3.py",
                     "scripts/rr_vartrace_rescore_20261025/vt_rescore.py",
                     "data/rr_surface_v1"):
        if not (root / relative).exists():
            result["problems"].append("Runtime dependency missing: " + relative)
    if result["problems"]:
        result["status"] = "FAIL"
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--check-tokenizer", action="store_true")
    ap.add_argument("--receipt", type=Path)
    args = ap.parse_args()
    result = check(args.root, args.check_tokenizer)
    output = json.dumps(result, indent=2) + "\n"
    if args.receipt:
        with args.receipt.open("x", encoding="utf-8") as stream:
            stream.write(output)
    print(output)
    raise SystemExit(0 if result["status"] == "PASS" else 1)
