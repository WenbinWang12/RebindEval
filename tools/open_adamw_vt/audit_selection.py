"""Recheck completed LR candidates locally using only Seen and Val.

Run from the repository root with the two directories as positional arguments:
    python tools/open_adamw_vt/audit_selection.py reports/open_adamw_vt_20261216/grid reports/open_adamw_vt_20261216/probes
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "e4f_code" / "vartrace")]
import lr_select
import vt_task

HASHES = {
    "G1": "808f2ed1115d7528f2c3cd0a4c231d4dd21666d75954f48b4729d895ea82bec5",
    "S": "652e0e87db952c5fa63ea5e6a0c6db5d92587c02de87553435c15298570a944b",
}

LITTLE_HARDWARE = frozenset({"NVIDIA H100 NVL", "NVIDIA H200 NVL"})


def check_little_gpu(config):
    """Only the two approved GPU types and the frozen 5B configuration may mix."""
    if ((config["repo"], config["REVISION"]) != lr_select.CHECKPOINTS["little5b"]
            or config["gpu"] not in LITTLE_HARDWARE
            or config["microbatch"] != 2 or config["global_batch"] != 64):
        raise ValueError("Unexpected LittleLearner-5B hardware, revision or batch configuration")
    return config["gpu"]


def reference(probes, panel):
    raw = (probes / f"probe_{panel}.jsonl").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != HASHES[panel]:
        raise ValueError(f"Unexpected {panel} panel SHA256")
    return {r["id"]: r for r in map(json.loads, raw.splitlines())}


def verify_panel(cell, panel, bank):
    path = cell / f"step0682_{panel}.jsonl"
    remaining = set(bank)
    totals, correct = Counter(), Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            key = record["id"]
            if key not in remaining:
                raise ValueError(f"{path}: duplicate or unknown ID {key}")
            remaining.remove(key)
            row = bank[key]
            check = vt_task.check(row, record["generated_text"])
            expected = {k: row[k] for k in ("family_id", "tier", "parent_id")}
            expected.update(gold_answer=row["answer"], exact=check["solution_correct"],
                            predicted_answer=check["predicted_answer"], answer=check["answer_correct"])
            group = row["family_id"]
            if panel == "S":
                expected.update({k: row[k] for k in ("probe_unit", "selection_condition")})
                group = row["selection_condition"], row["probe_unit"]
            for field, value in expected.items():
                if type(record[field]) is not type(value) or record[field] != value:
                    raise ValueError(f"{path}: {key} disagrees on {field}")
            totals[group] += 1
            correct[group] += check["solution_correct"]
    if remaining:
        raise ValueError(f"{path}: {len(remaining)} missing predictions")
    # The reference is balanced, so independent integer totals reproduce
    # the family and unit macro averages without reusing lr_select._panel.
    if panel == "G1":
        if totals != {f"vt{i:02d}": 16 for i in range(16)}:
            raise ValueError(f"{path}: unbalanced Seen families")
        frequent = {r["family_id"] for r in bank.values() if r["tier"] < 2}
        g1 = 100 * sum(correct[f] for f in frequent) / 128
        return dict(g1=g1, g1_all=100 * sum(correct.values()) / 256, eligible=g1 >= 90)
    scores = {}
    for cond in ("namex", "bothx"):
        units = [(cond, f"vt{i:02d}/s{j}") for i in range(16) for j in range(2)]
        if any(totals[u] != 8 for u in units):
            raise ValueError(f"{path}: unbalanced {cond} units")
        scores[cond] = 100 * sum(correct[u] for u in units) / 256
    return dict(**scores, score=sum(scores.values()) / 2)


def audit(grid, probes):
    banks = {panel: reference(probes, panel) for panel in HASHES}
    # COMPLETE is only an existence marker. Its contents and the combined
    # step summary include held-out metrics and must never be opened here.
    done = {p.parent.name for p in grid.glob("*/COMPLETE.json")
            if p.is_file() and p.parent.name not in {f"{m}_base" for m in lr_select.MODELS}}
    groups = []
    checked = set()
    for model in lr_select.MODELS:
        reference_settings = None
        for arm in lr_select.INITIAL:
            decision = lr_select.decide(grid, model, arm)
            for row in decision["rows"]:
                name = row["cell"]
                if name not in done or name in checked:
                    raise ValueError(f"Unexpected candidate {name}")
                cfg = json.loads((grid / name / "config.json").read_bytes())
                settings = {k: cfg[k] for k in (
                    "data", "seed", "gpu", "microbatch", "offload", "global_batch", "partition",
                    "torch", "transformers", "cuda", "autocast", "fp32_matmul", "code_sha256",
                    "warmup", "schedule_steps", "clip")}
                if model == "little5b":
                    check_little_gpu(cfg)
                    del settings["gpu"]
                if reference_settings is None:
                    reference_settings = settings
                if settings != reference_settings:
                    changed = [k for k, v in settings.items() if v != reference_settings[k]]
                    raise ValueError(f"Settings changed during {model} search in {name}: {changed}")
                for panel, bank in banks.items():
                    for field, value in verify_panel(grid / name, panel, bank).items():
                        if row[field] != value:
                            raise ValueError(f"{name}: {field} recalculated {value}, selected {row[field]}")
                checked.add(name)
            eligible = [r for r in decision["rows"] if r["eligible"]]
            winner = min(eligible, key=lambda r: (-r["score"], r["lr"])) if eligible and not decision["missing"] else None
            if decision["best_cell"] != (winner["cell"] if winner else None):
                raise ValueError(f"Unexpected winner in {model}/{arm}")
            groups.append(decision)
    if checked != done:
        raise ValueError(f"Completed candidates missing from selection: {sorted(done - checked)}")
    return dict(cells=len(checked), checked_rows=len(checked) * sum(map(len, banks.values())),
                probe_sha256=HASHES, decisions=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("probes", type=Path)
    args = parser.parse_args()
    if not args.grid.is_dir():
        parser.error(f"Missing grid directory {args.grid}")
    try:
        print(json.dumps(audit(args.grid, args.probes), indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))
