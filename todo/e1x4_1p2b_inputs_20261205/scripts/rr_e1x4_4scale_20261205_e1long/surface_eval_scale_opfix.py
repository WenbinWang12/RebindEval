"""RR-surface-v5 scale study, read-only evaluation of one run on probes M, G1, G2 (the E1 procedure unchanged:
FP32 eager, no TF32). --steps scores a subset of the registered weight steps (the worker scores the final step,
the remaining steps run later from the same weights); W&B runs offline where the campaign says so.

Inherited description (RR-surface-v4 E1): every registered weight step of one run on probes M, G1, G2.

Same generation and scoring procedure as surface_eval_x.py (greedy, full Answer-line
stop, official full-solution validation on the reconstructed Problem); production
batch 64 with the batch-1 identity check on the first four rows of every panel at the
first scored step. New: the teacher-forced gold NLL of every probe row (per-token CE on
target+EOS, exactly the training tokenization), and one process scores all weight
steps of the run. With --delete-weights a weight file is removed only after its step's
COMPLETE receipt is written (the final full checkpoint is never touched).
E1s: the Answer-line stop check is incremental (same decisions, verified token-for-token
against the full re-check; the full check made evaluation CPU-bound on looping outputs).
"""
from __future__ import annotations

import traceback
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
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
    text = Path(path).read_text(encoding="utf-8-sig")
    if not text.endswith("\n"):
        raise ValueError(f"Unterminated JSONL: {path}")
    return [json.loads(x) for x in text.splitlines() if x.strip()]


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def summarize(records):
    by_family = collections.defaultdict(list)
    by_unit = collections.defaultdict(list)
    for r in records:
        by_family[r["family_id"]].append(r)
        by_unit[r["probe_unit"]].append(r)
    mean = lambda xs: sum(xs) / len(xs)
    family = {f: {"n": len(p), "level": p[0]["level"], "exposures": p[0]["family_exposures"],
                  "official": mean([float(r["official_solution_correct"]) for r in p]),
                  "answer": mean([float(r["answer_correct"]) for r in p]),
                  "gold_nll": mean([r["gold_nll"] for r in p])} for f, p in sorted(by_family.items())}
    units = {u: {"n": len(p), "official": mean([float(r["official_solution_correct"]) for r in p]),
                 "gold_nll": mean([r["gold_nll"] for r in p])} for u, p in sorted(by_unit.items())}
    levels = collections.defaultdict(list)
    for f, item in family.items():
        levels[item["level"]].append(item)
    return {"n": len(records), "family": family, "unit": units,
            "level": {str(k): {"families": len(v), "official": mean([x["official"] for x in v]),
                               "gold_nll": mean([x["gold_nll"] for x in v])} for k, v in sorted(levels.items())},
            "failure_reasons": dict(collections.Counter(r["failure_reason"] for r in records))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--delete-weights", action="store_true")
    ap.add_argument("--limit-rows", type=int)
    ap.add_argument("--steps", default="", help="comma list, a subset of the cell's eval_steps (default: all)")
    args = ap.parse_args()
    campaign = read(args.campaign)
    if args.limit_rows is not None and campaign["phase"] != "SMOKE":
        raise ValueError("--limit-rows is a smoke-only option")
    root = Path(campaign["root"])
    campaign_hash = sha(args.campaign)
    for key, sub in {
        "HF_HOME": "cache/huggingface", "WANDB_DIR": "wandb/rr_surface_v4",
        "WANDB_CACHE_DIR": "wandb_cache", "WANDB_DATA_DIR": "wandb_data",
        "WANDB_CONFIG_DIR": "wandb_config", "TMPDIR": "tmp/rr_surface_v4",
    }.items():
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
    sys.path[:0] = [str(Path(__file__).parent), str(root / "scripts/rr_surface_v3_20261021"),
                   str(root / "scripts/reeval_v2_20261020"),
                   str(root / "Muon_Rare_Composition_Pilot_v1"), str(root / "iGSM_legacy_a1ed1d0")]
    from reeval_runner import full_boundary, ANSWER_MARKER
    from surface_compile_v3 import BuilderV2
    from rrpilot.score import parse_answer
    from train_surface import _load_model, _load_tokenizer, encode_example, _collate
    from reuse.fantastic_loader import snapshot_file_manifest
    from tools.sol_parser import Parser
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
    for key, expected in {
        "optimizer": cell["optimizer"], "main_lr": cell["main_lr"], "aux_lr": 3e-5,
        "global_batch_size": 64, "schedule_total_steps": cell["schedule_total_steps"], "steps": cell["steps"],
        "warmup_steps": 48, "weight_decay": 0.0, "seed": 20261022, "precision": "fp32",
        "trainer_protocol": campaign["trainer_protocol"], "matmul_precision": cell["matmul_precision"],
        "weight_steps": cell["eval_steps"],
        "muon_components": cell.get("muon_components", "all"), "adamw_hidden_lr": cell.get("adamw_hidden_lr", 0.0),
        "spectral_power": cell.get("spectral_power", 0.0), "spectral_anneal_steps": cell.get("spectral_anneal_steps", 0),
        "switch_step": cell.get("switch_step", 0), "switch_adamw_lr": cell.get("switch_adamw_lr", 0.0),
    }.items():
        if recipe[key] != expected:
            raise ValueError(f"Run recipe does not match registered cell: {key}")
    contract = recipe["dataset_contract"]
    data_root = Path(campaign["data_root"])
    from surface_contract import PROTOCOL as REGISTERED_PROTOCOL
    if (contract["protocol"] != REGISTERED_PROTOCOL or contract["rotation"] != cell["rotation"]
            or contract["order_seed"] != cell["order_seed"]
            or contract["manifest_sha256"] != sha(data_root / "manifest.json")):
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
    eval_plan = read(data_root / "eval_plan.json")
    builder = BuilderV2(root, eval_plan)
    panels = []
    for name in ("M", "G1", "G2"):
        item = campaign["probes"][name]
        data = rows(item["path"])
        if len(data) != item["rows"] or sha(item["path"]) != item["sha256"]:
            raise ValueError("Changed probe panel")
        panels.append((name, data[:args.limit_rows] if args.limit_rows else data))

    # A complete Answer line can only appear on the step whose newest token is EOS or decodes to a
    # line break (earlier decoded text is stable), so the full decode + regex runs only on those
    # steps. Decisions are identical to re-checking every row at every step (STOP_EQUIV_*.json).
    linebreak = {i for i in range(len(tokenizer))
                 if any(c in tokenizer.decode([i], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                        for c in "\r\n")}

    class Stop(StoppingCriteria):
        def __init__(self, width, n):
            self.width = width
            self.finished = [None] * n

        def __call__(self, input_ids, scores, **kwargs):
            done = []
            for i, tok in enumerate(input_ids[:, -1].tolist()):
                if self.finished[i] is not None:
                    done.append(True)
                    continue
                if tok != eos_id and tok not in linebreak:
                    done.append(False)
                    continue
                ids = input_ids[i, self.width:].tolist()
                eos = eos_id in ids
                clean = ids[:ids.index(eos_id)] if eos else ids
                text = tokenizer.decode(clean, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                boundary = full_boundary(text)
                if boundary is not None or eos:
                    self.finished[i] = {"raw_generated_text": text,
                        "generated_text": text[:boundary] if boundary is not None else text,
                        "generated_token_ids": clean, "generated_tokens": len(clean),
                        "hit_eos": eos, "hit_token_cap": False,
                        "stop_reason": "answer_line" if boundary is not None else "eos"}
                    done.append(True)
                else:
                    done.append(False)
            return torch.tensor(done, device=input_ids.device, dtype=torch.bool)

    def generate(batch, batch_size=64):
        result = []
        with torch.inference_mode():
            for start in range(0, len(batch), batch_size):
                part = batch[start:start+batch_size]
                enc = tokenizer([r["prompt"] for r in part], add_special_tokens=False,
                                padding=True, truncation=False, return_tensors="pt")
                width = enc["input_ids"].shape[1]
                if width > 1024 or width + 768 > 2048:
                    raise ValueError("Overlength evaluation prompt")
                stop = Stop(width, len(part))
                output = model.generate(input_ids=enc["input_ids"].to(device),
                    attention_mask=enc["attention_mask"].to(device), do_sample=False,
                    max_new_tokens=768, pad_token_id=pad_id, eos_token_id=eos_id,
                    stopping_criteria=StoppingCriteriaList([stop]), use_cache=True)
                suffix = output[:, width:].detach().cpu().tolist()
                for i, token_ids in enumerate(suffix):
                    record = stop.finished[i]
                    if record is None:
                        eos = eos_id in token_ids
                        clean = token_ids[:token_ids.index(eos_id)] if eos else token_ids
                        text = tokenizer.decode(clean, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                        record = {"raw_generated_text": text, "generated_text": text,
                                  "generated_token_ids": clean, "generated_tokens": len(clean),
                                  "hit_eos": eos, "hit_token_cap": not eos,
                                  "stop_reason": "eos" if eos else "token_cap"}
                    result.append(record)
        return result

    def gold_nll(batch, batch_size=32):
        """Per-row mean CE of target+EOS under the training tokenization (right padding)."""
        out = []
        with torch.inference_mode():
            for start in range(0, len(batch), batch_size):
                enc = [encode_example(r, tokenizer, max_context=2048, max_prompt_tokens=1024,
                                      max_target_tokens=768) for r in batch[start:start+batch_size]]
                b = _collate(enc, pad_id)
                logits = model(input_ids=b["input_ids"].to(device),
                               attention_mask=b["attention_mask"].to(device), use_cache=False).logits
                shifted = b["labels"][:, 1:].to(device)
                mask = shifted.ne(-100)
                ce = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), shifted,
                                     reduction="none", ignore_index=-100)
                per_row = (ce * mask).sum(-1) / mask.sum(-1)
                out.extend(zip(per_row.tolist(), mask.sum(-1).tolist()))
        return out

    def score(row, prediction):
        problem = builder.build(row)
        text = prediction["generated_text"]
        marker = ANSWER_MARKER.search(text)
        solution = text[:marker.start()] if marker else text
        answer = parse_answer(text)
        if not solution.strip():
            # v5: an empty solution is incorrect; the legacy parser indexes gpt_sol[-1] and cannot take it
            return {"predicted_answer": answer, "parse_ok": answer is not None, "answer_correct": answer == row["answer"],
                    "official_solution_correct": False, "solution_parsed": False, "failure_reason": "empty_solution"}
        try:
            ok, _, _ = builder.true_correct(" " + solution.strip(), problem)
        except ValueError as exc:
            # opfix: the legacy checker raises after setting correct = False when sol_op < n_op
            last = traceback.extract_tb(exc.__traceback__)[-1]
            if not (last.filename.endswith("tools/tools_test.py") and last.lineno == 155):
                raise
            parser = Parser(" " + solution.strip())
            return {"predicted_answer": answer, "parse_ok": answer is not None,
                    "answer_correct": answer == row["answer"], "official_solution_correct": False,
                    "solution_parsed": bool(parser.parsed), "failure_reason": "fewer_ops_than_problem"}
        parser = Parser(" " + solution.strip())
        reason = next((k for k in ("duplicated_symbol", "unknown_symbol", "hint_cal_not_match", "illegal_def_part")
                       if bool(getattr(parser, k, False))), None)
        reason = reason or ("ok" if ok else "parsed_but_official_false" if parser.parsed else "parser_rejection")
        return {"predicted_answer": answer, "parse_ok": answer is not None,
                "answer_correct": answer == row["answer"],
                "official_solution_correct": bool(ok), "solution_parsed": bool(parser.parsed),
                "failure_reason": reason}

    steps_to_score = [int(s) for s in args.steps.split(",") if s.strip()] or list(cell["eval_steps"])
    if not set(steps_to_score) <= set(cell["eval_steps"]):
        raise ValueError("--steps must be registered evaluation steps")
    wb_id = f"{cell['id']}-eval" + ("" if steps_to_score == list(cell["eval_steps"]) else "-s" + "-".join(map(str, steps_to_score)))
    wb = wandb.init(entity=campaign["wandb_entity"], project=campaign["wandb_project"],
                    id=wb_id, name=wb_id, resume="allow" if os.environ["WANDB_MODE"] == "online" else None,
                    mode=os.environ["WANDB_MODE"], group=campaign["wandb_group"],
                    job_type="surface-v5-scale-evaluation",
                    config={"campaign_sha256": campaign_hash, "cell": cell["id"], "phase": campaign["phase"],
                            "source": cell["source"], "optimizer": cell["optimizer"], "main_lr": cell["main_lr"],
                            "rotation": cell["rotation"], "order_seed": cell["order_seed"],
                            "host_class": cell.get("host_class"), "eval_steps": cell["eval_steps"],
                            "batch_size": 64, "fp32": True, "tf32": False, "greedy": True,
                            "host": socket.gethostname()},
                    settings=wandb.Settings(_disable_stats=True))
    checked = False
    for step in steps_to_score:
        out = Path(campaign["eval_root"]) / cell["id"] / f"step{step:04d}"
        weights = run_dir / f"weights-{step:04d}.pt"
        if (out / "COMPLETE.json").exists():
            d = read(out / "COMPLETE.json")
            assert d["campaign_sha256"] == campaign_hash and d["weights_sha256"] == reports[step]["sha256"]
            for f in d["files"]:
                assert sha(out / f["name"]) == f["sha256"]
            if args.delete_weights and weights.exists():
                weights.unlink()
            continue
        if sha(weights) != reports[step]["sha256"]:
            raise ValueError("Weight bytes differ from the training receipt")
        out.mkdir(parents=True, exist_ok=True)
        for stale in out.glob("*.jsonl"):
            stale.unlink()   # partial outputs of an interrupted step are recomputed, never merged
        state = torch.load(weights, map_location="cpu", weights_only=False)
        if (state["format"] != "rr-surface-weights-v1" or state["step"] != step
                or state["data_cursor"] != step * 64 or state["source_manifest"] != actual_source
                or state["data_hash"] != recipe["data_hash"] or state["recipe_hash"] != recipe["recipe_hash"]):
            raise ValueError("Weight state does not match training metadata")
        consumed = state["actual_consumption"]
        if consumed["committed_events"] != step * 64 or consumed["consumed_events"] != step * 64:
            raise ValueError("Weights lack matching actual consumption evidence")
        model.load_state_dict(state["model"], strict=True)
        del state
        started = time.time()
        summaries = {}
        for name, data in panels:
            serial = None if checked else generate(data[:4], 1)
            generated = generate(data)
            if serial is not None:
                if [r["generated_token_ids"] for r in serial] != [r["generated_token_ids"] for r in generated[:4]]:
                    raise ValueError("Greedy generation changes with evaluation batch size")
                save(out / f"{name}_BATCH_CHECK.json", {"status": "pass", "compared": 4, "production_batch": 64})
            nll = gold_nll(data)
            records = []
            for row, prediction, (loss, count) in zip(data, generated, nll):
                records.append({"id": row["id"], "parent_id": row["parent_id"], "family_id": row["family_id"],
                    "tier": row["tier"], "level": level_of[row["family_id"]],
                    "family_exposures": exposure[row["family_id"]], "probe": name,
                    "probe_unit": row["probe_unit"], "condition": row["condition"],
                    "name_mapping_index": row["name_mapping_index"], "order_index": row["order_index"],
                    "gold_answer": row["answer"],
                    "prompt_sha256": hashlib.sha256(row["prompt"].encode()).hexdigest(),
                    "weights_sha256": reports[step]["sha256"], "step": step, "source": cell["source"],
                    "optimizer": cell["optimizer"], "rotation": cell["rotation"], "order_seed": cell["order_seed"],
                    "gold_nll": loss, "gold_tokens": count, **score(row, prediction), **prediction})
            with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            summaries[name] = summarize(records)
            save(out / f"{name}_SUMMARY.json", summaries[name])
        checked = True
        log = {"eval_step": step, "eval_seconds": time.time() - started}
        for name, s in summaries.items():
            for level, item in s["level"].items():
                log[f"{name}/level{level}/official"] = item["official"]
                log[f"{name}/level{level}/gold_nll"] = item["gold_nll"]
        wb.log(log)
        result = {"status": "pass", "cell": cell["id"], "step": step, "campaign_sha256": campaign_hash,
                  "weights_sha256": reports[step]["sha256"], "summaries": summaries,
                  "elapsed_seconds": time.time() - started, "host": socket.gethostname(),
                  "gpu_peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                  "files": [{"name": p.name, "sha256": sha(p)} for p in sorted(out.glob("*.json*"))
                            if p.name not in ("COMPLETE.json",)]}
        save(out / "COMPLETE.json", result)
        if args.delete_weights:
            weights.unlink()
            result["weights_deleted_after_scoring"] = True
            save(out / "COMPLETE.json", result)
        print(json.dumps({"status": "pass", "step": step, "seconds": round(result["elapsed_seconds"]),
                          "M": summaries["M"]["level"], "G2": summaries["G2"]["level"]}), flush=True)
    wb.summary["validated"] = True
    wb.finish()


if __name__ == "__main__":
    main()
