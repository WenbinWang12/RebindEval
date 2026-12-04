"""VarTrace-v2 read-only evaluation of one run: vt_eval.py (v1) with per-cell data (each cell names its own data
root and probe panels: world x name-role regime) and the panel list taken from the cell (M, G1, G2, SW, CF at the
requested weight steps + panel S at the final step). Greedy decoding, FP32 eager, no TF32, batch 64 with the batch-1
identity check on the first four rows of every panel at the first scored step; exact solution/answer checking and the
first-error class (vt_task.check); teacher-forced gold NLL of every row. --delete-weights removes a weight file only
after its step's COMPLETE receipt is written.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sys
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def summarize(records):
    mean = lambda xs: sum(xs) / len(xs)
    by_family, by_unit, levels = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    for r in records:
        by_family[r["family_id"]].append(r)
        by_unit[r["probe_unit"]].append(r)
    family = {f: {"n": len(p), "level": p[0]["level"], "exposures": p[0]["family_exposures"], "depth": p[0]["depth"],
                  "official": mean([float(r["solution_correct"]) for r in p]),
                  "answer": mean([float(r["answer_correct"]) for r in p]),
                  "gold_nll": mean([r["gold_nll"] for r in p]),
                  "memorized_answer": mean([float(r.get("memorized_answer", False)) for r in p])}
              for f, p in sorted(by_family.items())}
    for item in family.values():
        levels[item["level"]].append(item)
    return {"n": len(records), "family": family,
            "unit": {u: {"n": len(p), "official": mean([float(r["solution_correct"]) for r in p])}
                     for u, p in sorted(by_unit.items())},
            "level": {str(k): {"families": len(v), "official": mean([x["official"] for x in v]),
                               "answer": mean([x["answer"] for x in v]), "gold_nll": mean([x["gold_nll"] for x in v]),
                               "memorized_answer": mean([x["memorized_answer"] for x in v])}
                      for k, v in sorted(levels.items())},
            "first_error": dict(collections.Counter(r["first_error"] for r in records))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--delete-weights", action="store_true")
    ap.add_argument("--limit-rows", type=int)
    ap.add_argument("--steps", default="")
    args = ap.parse_args()
    campaign = read(args.campaign)
    if args.limit_rows is not None and campaign["phase"] != "SMOKE":
        raise ValueError("--limit-rows is a smoke-only option")
    root = Path(campaign["root"])
    campaign_hash = sha(args.campaign)
    for key, sub in {"HF_HOME": "cache/huggingface", "WANDB_DIR": "wandb/rr_surface_v4", "WANDB_CACHE_DIR": "wandb_cache",
                     "WANDB_DATA_DIR": "wandb_data", "WANDB_CONFIG_DIR": "wandb_config",
                     "TMPDIR": "tmp/rr_surface_v4"}.items():
        p = root / sub
        p.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(p)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    os.environ["WANDB_MODE"] = campaign.get("wandb_mode", "online")
    if os.environ["WANDB_MODE"] == "online":
        os.environ["WANDB_API_KEY"] = (root / ".wandb_api_key").read_text().strip()
    for item in campaign["code_files"] + campaign["data_files"]:
        if sha(item["path"]) != item["sha256"]:
            raise ValueError(f"Changed frozen file: {item['path']}")
    sys.path[:0] = [str(Path(__file__).parent)]
    from vt_task import check
    from train_surface import _load_model, _load_tokenizer, encode_example, _collate
    from reuse.fantastic_loader import snapshot_file_manifest
    import torch
    import torch.nn.functional as F
    from transformers import StoppingCriteria, StoppingCriteriaList
    import wandb

    cell = next(c for c in campaign["cells"] if c["id"] == args.cell)
    parent = Path(cell["source_path"])
    expected_source = read(campaign["source_manifest_path"])["sources"][cell["source"]]
    actual_source = snapshot_file_manifest(parent)
    if str(parent) != expected_source["path"] or actual_source != expected_source["file_manifest"]:
        raise ValueError("Pretrained source identity or bytes changed")
    run_dir = Path(cell["run_dir"])
    manifest = read(run_dir / "run_manifest.json")
    recipe = read(run_dir / "recipe.json")
    if manifest["status"] != "pass" or manifest["steps"] != cell["steps"]:
        raise ValueError("Training parent is incomplete")
    for key, expected in {"optimizer": cell["optimizer"], "main_lr": cell["main_lr"], "aux_lr": cell["aux_lr"],
                          "global_batch_size": 64, "schedule_total_steps": cell["schedule_total_steps"],
                          "steps": cell["steps"], "warmup_steps": 48, "weight_decay": 0.0, "seed": 20261022,
                          "precision": "fp32", "trainer_protocol": campaign["trainer_protocol"],
                          "matmul_precision": cell["matmul_precision"], "weight_steps": cell["eval_steps"]}.items():
        if recipe[key] != expected:
            raise ValueError(f"Run recipe does not match registered cell: {key}")
    contract = recipe["dataset_contract"]
    data_root = Path(cell["data_root"])
    if (contract["protocol"] != "RR-vartrace-v1-E1" or contract["rotation"] != cell["rotation"]
            or contract["order_seed"] != cell["order_seed"] or contract["manifest_sha256"] != sha(data_root / "manifest.json")):
        raise ValueError("Run was trained on a different schedule or data registration")
    actual = read(run_dir / "ACTUAL_CONSUMPTION.json")
    if actual != manifest["actual_consumption"] or sha(actual["path"]) != actual["sha256"]:
        raise ValueError("Actual consumption receipt/manifest differ or ledger changed")
    if actual["committed_events"] != cell["steps"] * 64 or actual_source != recipe["source_manifest"]:
        raise ValueError("Training exposure incomplete or source changed")
    exposure = contract["family_exposures"]
    level_of = {f: q["level"] for f, q in read(data_root / "manifest.json")["schedules"][contract["schedule"]]["quotas"].items()}
    reports = {r["step"]: r for r in manifest["weight_reports"]}
    if sorted(reports) != cell["eval_steps"]:
        raise ValueError("Weight receipts differ from the registered evaluation steps")
    steps_to_score = [int(s) for s in args.steps.split(",") if s.strip()] or list(cell["eval_steps"])
    if not set(steps_to_score) <= set(cell["eval_steps"]):
        raise ValueError("--steps must be registered evaluation steps")

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    device = torch.device("cuda:0")
    tokenizer = _load_tokenizer(parent)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
    model = _load_model(parent, device)
    model.eval()
    model.requires_grad_(False)
    model.config.use_cache = True
    panels = []
    for name, item in cell["probes"].items():
        data = rows(item["path"])
        if len(data) != item["rows"] or sha(item["path"]) != item["sha256"]:
            raise ValueError("Changed probe panel")
        panels.append((name, data[:args.limit_rows] if args.limit_rows else data))
    answer_line = re.compile(r"Answer:\s*-?\d+\s*\n")
    linebreak = {i for i in range(len(tokenizer))
                 if any(c in tokenizer.decode([i], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                        for c in "\r\n")}

    class Stop(StoppingCriteria):
        def __init__(self, width, n):
            self.width, self.finished = width, [None] * n

        def __call__(self, input_ids, scores, **kwargs):
            done = []
            for i, tok in enumerate(input_ids[:, -1].tolist()):
                if self.finished[i] is None and (tok == eos_id or tok in linebreak):
                    ids = input_ids[i, self.width:].tolist()
                    eos = eos_id in ids
                    clean = ids[:ids.index(eos_id)] if eos else ids
                    text = tokenizer.decode(clean, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    m = answer_line.search(text)
                    if m or eos:
                        self.finished[i] = {"generated_text": text[:m.end()].rstrip("\n") if m else text,
                                            "generated_token_ids": clean, "hit_eos": eos,
                                            "stop_reason": "answer_line" if m else "eos"}
                done.append(self.finished[i] is not None)
            return torch.tensor(done, device=input_ids.device, dtype=torch.bool)

    def generate(batch, batch_size=64):
        result = []
        with torch.inference_mode():
            for start in range(0, len(batch), batch_size):
                part = batch[start:start + batch_size]
                enc = tokenizer([r["prompt"] for r in part], add_special_tokens=False, padding=True, return_tensors="pt")
                width = enc["input_ids"].shape[1]
                stop = Stop(width, len(part))
                output = model.generate(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device),
                                        do_sample=False, max_new_tokens=256, pad_token_id=pad_id, eos_token_id=eos_id,
                                        stopping_criteria=StoppingCriteriaList([stop]), use_cache=True)
                for i, ids in enumerate(output[:, width:].detach().cpu().tolist()):
                    rec = stop.finished[i]
                    if rec is None:
                        eos = eos_id in ids
                        clean = ids[:ids.index(eos_id)] if eos else ids
                        rec = {"generated_text": tokenizer.decode(clean, skip_special_tokens=False,
                                                                  clean_up_tokenization_spaces=False),
                               "generated_token_ids": clean, "hit_eos": eos, "stop_reason": "eos" if eos else "token_cap"}
                    result.append(rec)
        return result

    def gold_nll(batch, batch_size=64):
        out = []
        with torch.inference_mode():
            for start in range(0, len(batch), batch_size):
                enc = [encode_example(r, tokenizer, max_context=2048, max_prompt_tokens=1024, max_target_tokens=768)
                       for r in batch[start:start + batch_size]]
                b = _collate(enc, pad_id)
                logits = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device),
                               use_cache=False).logits
                shifted = b["labels"][:, 1:].to(device)
                mask = shifted.ne(-100)
                ce = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), shifted, reduction="none", ignore_index=-100)
                out.extend(zip(((ce * mask).sum(-1) / mask.sum(-1)).tolist(), mask.sum(-1).tolist()))
        return out

    wb_id = f"{cell['id']}-eval" + ("" if steps_to_score == list(cell["eval_steps"]) else "-s" + "-".join(map(str, steps_to_score)))
    wb = wandb.init(entity=campaign["wandb_entity"], project=campaign["wandb_project"], id=wb_id, name=wb_id,
                    mode=os.environ["WANDB_MODE"], resume="allow" if os.environ["WANDB_MODE"] == "online" else None, group=campaign["wandb_group"], job_type="vartrace-evaluation",
                    config={"campaign_sha256": campaign_hash, "cell": cell["id"], "source": cell["source"],
                            "optimizer": cell["optimizer"], "main_lr": cell["main_lr"], "rotation": cell["rotation"],
                            "world": cell["world"], "regime": cell["regime"],
                            "order_seed": cell["order_seed"], "eval_steps": steps_to_score, "fp32": True, "tf32": False},
                    settings=wandb.Settings(_disable_stats=True))
    checked = False
    for step in steps_to_score:
        out = Path(campaign["eval_root"]) / cell["id"] / f"step{step:04d}"
        weights = run_dir / f"weights-{step:04d}.pt"
        if (out / "COMPLETE.json").exists():
            if args.delete_weights and weights.exists():
                weights.unlink()
            continue
        if sha(weights) != reports[step]["sha256"]:
            raise ValueError("Weight bytes differ from the training receipt")
        out.mkdir(parents=True, exist_ok=True)
        state = torch.load(weights, map_location="cpu", weights_only=False)
        if (state["format"] != "rr-surface-weights-v1" or state["step"] != step or state["data_cursor"] != step * 64
                or state["source_manifest"] != actual_source or state["data_hash"] != recipe["data_hash"]
                or state["recipe_hash"] != recipe["recipe_hash"]):
            raise ValueError("Weight state does not match training metadata")
        model.load_state_dict(state["model"], strict=True)
        del state
        started, summaries = time.time(), {}
        for name, data in panels:
            if name == "S" and step != cell["steps"]:
                continue
            serial = None if checked else generate(data[:4], 1)
            generated = generate(data)
            if serial is not None:
                if [r["generated_token_ids"] for r in serial] != [r["generated_token_ids"] for r in generated[:4]]:
                    raise ValueError("Greedy generation changes with evaluation batch size")
                save(out / f"{name}_BATCH_CHECK.json", {"status": "pass", "compared": 4, "production_batch": 64})
            nll = gold_nll(data)
            records = []
            for row, pred, (loss, count) in zip(data, generated, nll):
                records.append({"id": row["id"], "parent_id": row["parent_id"], "family_id": row["family_id"],
                                "tier": row["tier"], "depth": row["depth"], "level": level_of[row["family_id"]],
                                "family_exposures": exposure[row["family_id"]], "probe": name,
                                "probe_unit": row["probe_unit"], "condition": row["condition"],
                                "gold_answer": row["answer"], "step": step, "source": cell["source"],
                                "optimizer": cell["optimizer"], "rotation": cell["rotation"],
                                "order_seed": cell["order_seed"], "world": cell["world"], "regime": cell["regime"],
                                "gold_nll": loss, "gold_tokens": count,
                                **check(row, pred["generated_text"]), **pred})
            with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            summaries[name] = summarize(records)
            save(out / f"{name}_SUMMARY.json", summaries[name])
            if name == "S":
                score = {}
                for cond in ("namex", "bothx"):
                    units = collections.defaultdict(list)
                    for r in records:
                        if r["condition"] == cond:
                            units[r["probe_unit"]].append(r["solution_correct"])
                    score[cond] = 100 * sum(sum(v) / len(v) for v in units.values()) / len(units)
                s_out = Path(campaign["report_root"]) / "S" / cell["id"]
                s_out.mkdir(parents=True, exist_ok=True)
                save(s_out / "COMPLETE.json", {"status": "pass", "cell": cell["id"], "main_lr": cell["main_lr"],
                                               "select_namex": score["namex"], "select_bothx": score["bothx"],
                                               "selection_score": (score["namex"] + score["bothx"]) / 2})
        checked = True
        log = {"eval_step": step, "eval_seconds": time.time() - started}
        for name, s in summaries.items():
            for level, item in s["level"].items():
                log[f"{name}/level{level}/official"] = item["official"]
        wb.log(log)
        result = {"status": "pass", "cell": cell["id"], "step": step, "campaign_sha256": campaign_hash,
                  "weights_sha256": reports[step]["sha256"], "summaries": summaries,
                  "elapsed_seconds": time.time() - started, "host": socket.gethostname(),
                  "gpu_peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                  "files": [{"name": p.name, "sha256": sha(p)} for p in sorted(out.glob("*.json*"))
                            if p.name != "COMPLETE.json"]}
        save(out / "COMPLETE.json", result)
        if args.delete_weights:
            weights.unlink()
            result["weights_deleted_after_scoring"] = True
            save(out / "COMPLETE.json", result)
        print(json.dumps({"status": "pass", "step": step, "seconds": round(result["elapsed_seconds"]),
                          **{n: s["level"] for n, s in summaries.items() if n in ("M", "G2", "CF")}}), flush=True)
    wb.summary["validated"] = True
    wb.finish()


if __name__ == "__main__":
    main()
