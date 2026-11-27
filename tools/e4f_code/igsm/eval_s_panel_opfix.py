"""opfix copy of eval_s_panel.py (2026-10-28, new server): see the except clause; otherwise identical.

E1-LR (read-only, no training): score one run's final full checkpoint on the LR-selection panel S.

Greedy generation with the E1 evaluation settings (batch 64, 768 new tokens, incremental Answer-line
stop verified equal to the full check), official full-solution validation. Writes S.jsonl and a
summary with the unit-macro accuracy per selection condition (namex, bothx) and their mean.
"""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path("/home/wenbin/Muon_reasoning")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--panel", type=Path, required=True, help="probe_S.jsonl")
    ap.add_argument("--panel-sha256", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out / args.cell
    if (out / "COMPLETE.json").exists():
        print(json.dumps({"status": "already_complete", "cell": args.cell}))
        return
    if sha(args.panel) != args.panel_sha256:
        raise ValueError("selection panel changed")
    campaign = json.loads(args.campaign.read_text())
    cell = next(c for c in campaign["cells"] if c["id"] == args.cell)
    for key, sub in {"HF_HOME": "cache/huggingface", "TMPDIR": "tmp/rr_surface_v4"}.items():
        os.environ[key] = str(ROOT / sub)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    sys.path[:0] = [str(Path(__file__).parent), str(ROOT / "scripts/rr_surface_v3_20261021"),
                   str(ROOT / "scripts/reeval_v2_20261020"), str(ROOT / "Muon_Rare_Composition_Pilot_v1"),
                   str(ROOT / "iGSM_legacy_a1ed1d0")]
    from reeval_runner import full_boundary, ANSWER_MARKER
    from surface_compile_v3 import BuilderV2
    from train_surface import _load_model, _load_tokenizer
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    run = Path(cell["run_dir"])
    final = cell["steps"]
    ckpt = run / f"checkpoint-{final:04d}.pt"
    report = [r for r in json.loads((run / "run_manifest.json").read_text())["checkpoint_reports"] if r["step"] == final]
    if len(report) != 1 or sha(ckpt) != report[0]["sha256"]:
        raise ValueError("final checkpoint bytes differ from the training receipt")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    parent = Path(cell["source_path"])
    tokenizer = _load_tokenizer(parent)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
    model = _load_model(parent, device)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    del state
    model.eval()
    model.requires_grad_(False)
    model.config.use_cache = True
    builder = BuilderV2(ROOT, json.loads((Path(campaign["data_root"]) / "eval_plan.json").read_text()))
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
                    boundary = full_boundary(text)
                    if boundary is not None or eos:
                        self.finished[i] = text[:boundary] if boundary is not None else text
                done.append(self.finished[i] is not None)
            return torch.tensor(done, device=input_ids.device, dtype=torch.bool)

    rows = [json.loads(x) for x in args.panel.read_text().splitlines() if x.strip()]
    started = time.time()
    records = []
    with torch.inference_mode():
        for start in range(0, len(rows), 64):
            part = rows[start:start + 64]
            enc = tokenizer([r["prompt"] for r in part], add_special_tokens=False, padding=True,
                            truncation=False, return_tensors="pt")
            width = enc["input_ids"].shape[1]
            stop = Stop(width, len(part))
            output = model.generate(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device),
                                    do_sample=False, max_new_tokens=768, pad_token_id=pad_id, eos_token_id=eos_id,
                                    stopping_criteria=StoppingCriteriaList([stop]), use_cache=True)
            for i, ids in enumerate(output[:, width:].detach().cpu().tolist()):
                text = stop.finished[i]
                if text is None:
                    clean = ids[:ids.index(eos_id)] if eos_id in ids else ids
                    text = tokenizer.decode(clean, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                r = part[i]
                marker = ANSWER_MARKER.search(text)
                solution = text[:marker.start()] if marker else text
                # v5: an empty solution is incorrect (the legacy parser indexes gpt_sol[-1])
                try:
                    ok = bool(solution.strip()) and builder.true_correct(" " + solution.strip(), builder.build(r))[0]
                except ValueError as exc:
                    # opfix (as surface_eval_scale_opfix.py): the legacy checker raises after setting correct = False when
                    # sol_op < n_op; that case is scored as incorrect, any other ValueError still raises
                    last = traceback.extract_tb(exc.__traceback__)[-1]
                    if not (last.filename.endswith("tools/tools_test.py") and last.lineno == 155):
                        raise
                    ok = False
                records.append({"id": r["id"], "family_id": r["family_id"], "unit": r["probe_unit"],
                                "condition": r["selection_condition"], "official_correct": bool(ok),
                                "generated_text": text})
    out.mkdir(parents=True, exist_ok=True)
    with (out / "S.jsonl").open("w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = {}
    for condition in ("namex", "bothx"):
        units = collections.defaultdict(list)
        for rec in records:
            if rec["condition"] == condition:
                units[rec["unit"]].append(rec["official_correct"])
        summary[condition] = 100 * sum(sum(v) / len(v) for v in units.values()) / len(units)
    result = {"status": "pass", "cell": cell["id"], "source": cell["source"], "optimizer": cell["optimizer"],
              "main_lr": cell["main_lr"], "rotation": cell["rotation"], "seed": cell["order_seed"],
              "checkpoint_sha256": report[0]["sha256"], "panel_sha256": args.panel_sha256,
              "select_namex": summary["namex"], "select_bothx": summary["bothx"],
              "selection_score": (summary["namex"] + summary["bothx"]) / 2, "seconds": time.time() - started}
    (out / "COMPLETE.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("cell", "main_lr", "selection_score")}))


if __name__ == "__main__":
    main()
