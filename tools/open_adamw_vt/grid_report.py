"""Summarize baseline and blinded Val selections, then audit the selected pair."""
import argparse
import json
from pathlib import Path
import time

from compare import ARMS, FULL, METRICS, compare, panel, pct, read
from lr_select import MODELS, decide
from rescore import rescore
from sources import pretraining
from audit_selection import check_little_gpu


def save(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def baseline(grid, data, name):
    root = grid / f"{name}_base"
    cfg = read(root / "config.json")
    receipt = read(root / "COMPLETE.json")
    scores = read(root / "step0000.json")
    if (cfg["repo"] != MODELS[name] or cfg["pretrain_optimizer"] != pretraining(cfg["repo"])
            or cfg["step"] or cfg["consumed"] or receipt["step"]
            or receipt["consumed"] or receipt["results"] != scores):
        raise ValueError("Inconsistent step-zero receipt")
    rescore(data, grid, name, 0)
    for pr, size in FULL.items():
        rows = list(panel(root / f"step0000_{pr}.jsonl", size).values())
        if scores[pr]["n"] != len(rows) or any(scores[pr][k] != pct(rows, k) for k in METRICS):
            raise ValueError(f"Wrong baseline score for {pr}")
        scores[pr].update(parsed=sum(r["predicted_answer"] is not None for r in rows),
                          token_cap=sum(r["stop_reason"] == "token_cap" for r in rows),
                          valid_count=sum(r["valid"] for r in rows),
                          answer_count=sum(r["answer"] for r in rows))
    return dict(repo=cfg["repo"], revision=cfg["REVISION"], step=0, probes=scores)


def check_pair_devices(folder, name, chosen, result):
    """Check every difference, keeping the actual device of each selected arm."""
    differences = result["differing_settings"]
    if name == "little5b":
        devices = {arm: check_little_gpu(read(folder / cell / "config.json"))
                   for arm, cell in chosen.items()}
        expected = ["gpu"] if len(set(devices.values())) > 1 else []
        if differences != expected:
            raise ValueError(f"Unexpected paired settings in {folder.name}/{name}: {differences}")
        result["gpu_by_arm"] = devices
    elif differences:
        raise ValueError(f"Incompatible runs in {folder.name}/{name}: {differences}")


def refresh(grid, data, name, out):
    base = out / f"{name}_baseline.json"
    if not (grid / f"{name}_base" / "COMPLETE.json").is_file():
        return False
    if not base.exists():
        save(base, baseline(grid, data, name))
    decisions = {arm: decide(grid, name, arm) for arm in ARMS}
    # Finalize the selection record before reading any trained Rebind outputs.
    save(out / f"{name}_lr.json", decisions)
    if not all(d["final"] for d in decisions.values()):
        return False
    chosen = {arm: d["best_cell"] for arm, d in decisions.items()}
    result = compare(grid, name, 682, selected=chosen)
    rescore(data, grid, name, 682, selected=chosen)
    before = read(base)
    check_pair_devices(grid, name, chosen, result)
    if before["revision"] != result["revision"]:
        raise ValueError("Incompatible runs")
    result["selected_cells"] = chosen
    for pr, score in result["probes"].items():
        score["baseline"] = before["probes"][pr]
        score["change_from_base_pp"] = {arm: score[arm]["valid"] - score["baseline"]["valid"] for arm in ARMS}
    save(out / f"{name}_selected.json", result)
    print(name, chosen, result["probes"]["G2"]["valid"], flush=True)
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("grid", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("models", nargs="+", choices=MODELS)
    p.add_argument("--wait", type=int, default=0, help="Maximum seconds to monitor")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.wait
    todo = args.models
    while todo:
        todo = [m for m in todo if not refresh(args.grid, args.data, m, args.out)]
        if not todo or time.monotonic() >= deadline:
            break
        time.sleep(60)
