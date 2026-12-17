"""Select one VarTrace peak learning rate from the final Seen and Val panels."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean
from sources import EXPANDED, MODELS as CHECKPOINTS, pretraining


MODELS = {name: spec[0] for name, spec in CHECKPOINTS.items()}
INITIAL = {"adamw": (1e-5, 3e-5, 1e-4), "muon": (1e-4, 3e-4, 1e-3)}
WIDE = {"adamw": (3e-6, 1e-5, 3e-5, 1e-4, 3e-4), "muon": (3e-5, 1e-4, 3e-4, 1e-3, 3e-3)}
FAMILIES = {f"vt{i:02d}": i % 4 for i in range(16)}
EXTENSIONS = 2


def neighbour(lr, side):
    """Same {1, 3} x 10^k half-decade progression as select_lr_vt.neighbour."""
    mantissa, exponent = map(int, f"{lr:.0e}".split("e"))
    if mantissa not in (1, 3) or side not in ("low", "high"):
        raise ValueError(f"Invalid rate or direction: {lr} {side}")
    if side == "low":
        return float(f"3e{exponent - 1}") if mantissa == 1 else float(f"1e{exponent}")
    return float(f"3e{exponent}") if mantissa == 1 else float(f"1e{exponent + 1}")


def rate_name(lr):
    mantissa, exponent = f"{lr:.0e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def _panel(path, selection):
    # Keep identities separate from predictions to compare the input across rates.
    identities = {}
    groups = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key, family = row["id"], row["family_id"]
            if key in identities or family not in FAMILIES or type(row["exact"]) is not bool:
                raise ValueError(f"Invalid or duplicate evaluation row {key} in {path}")
            if selection:
                cond = row["selection_condition"]
                unit = row["probe_unit"]
                if cond not in ("namex", "bothx") or not unit:
                    raise ValueError(f"Invalid validation condition/unit in {path}")
                group = (cond, unit)
            else:
                if row["tier"] != FAMILIES[family]:
                    raise ValueError(f"Unexpected Seen tier in {path}")
                group = family
            identities[key] = (family, group, row.get("parent_id"), row.get("gold_answer"))
            groups[group].append(row["exact"])
    if selection:
        # Each condition has two held-out maps per family and eight parents per map.
        result = {}
        for cond in ("namex", "bothx"):
            units = [values for (name, _), values in groups.items() if name == cond]
            if len(units) != 32 or any(len(v) != 8 for v in units):
                raise ValueError(f"Incomplete {cond} validation panel in {path}")
            result[cond] = 100 * fmean(fmean(values) for values in units)
        result["score"] = (result["namex"] + result["bothx"]) / 2
    else:
        if groups.keys() != FAMILIES.keys() or any(len(v) != 16 for v in groups.values()):
            raise ValueError(f"Incomplete Seen panel in {path}")
        g1 = 100 * fmean(fmean(v) for f, v in groups.items() if FAMILIES[f] < 2)
        result = dict(g1=g1, g1_all=100 * fmean(map(fmean, groups.values())), eligible=g1 >= 90)
    return result, identities


def decide(grid: Path, model: str, arm: str):
    """Return percentages and a decision only after every scheduled rate finishes."""
    if model not in MODELS or arm not in INITIAL:
        raise ValueError(f"Unknown model/optimizer: {model}/{arm}")
    grid = Path(grid)
    initial = (WIDE if model in EXPANDED else INITIAL)[arm]
    rates = list(initial)
    for _ in range(EXTENSIONS):
        rates.insert(0, neighbour(rates[0], "low"))
        rates.append(neighbour(rates[-1], "high"))
    cells = [grid / f"{model}_{arm}_{rate_name(lr)}" for lr in rates]
    # Include in-flight extensions and any gaps between an extension and the
    # initial grid. Never choose a winner from a partially completed sweep.
    scheduled = [i for i, cell in enumerate(cells)
                 if rates[i] in initial or cell.is_dir()]
    rows, missing, reference = [], [], None
    for i in range(min(scheduled), max(scheduled) + 1):
        cell, lr = cells[i], rates[i]
        # COMPLETE is a marker only. Its embedded scores are not used.
        if not all((cell / filename).is_file() for filename in
                   ("COMPLETE.json", "config.json", "step0682_G1.jsonl", "step0682_S.jsonl")):
            missing.append(cell.name)
            continue
        cfg = json.loads((cell / "config.json").read_text(encoding="utf-8"))
        if (cfg["repo"] != MODELS[model] or cfg["optimizer"] != arm or cfg["lr"] != lr
                or cfg["steps"] != 682 or cfg["global_batch"] != 64
                or cfg["data"]["schedule"] != "schedule_k0_s20261022"
                or cfg["pretrain_optimizer"] != pretraining(cfg["repo"]) or cfg["REVISION"] != CHECKPOINTS[model][1]
                or cfg["aux_lr"] != 3e-5 or cfg["weight_decay"] != 0 or not cfg["with_val"]):
            raise ValueError(f"Wrong checkpoint, schedule, or optimizer configuration in {cell}")
        seen, seen_ids = _panel(cell / "step0682_G1.jsonl", False)
        val, val_ids = _panel(cell / "step0682_S.jsonl", True)
        inputs = (cfg["REVISION"], cfg["data"], cfg["aux_lr"], seen_ids, val_ids)
        if reference is None:
            reference = inputs
        elif inputs != reference:
            raise ValueError(f"Input or auxiliary learning rate mismatch in {cell}")
        rows.append(dict(cell=cell.name, lr=lr, **seen, **val))

    eligible = [r for r in rows if r["eligible"]]
    best = max(eligible, key=lambda r: (r["score"], -r["lr"])) if eligible and not missing else None
    edge, next_lr, unresolved = None, None, False
    if best and best in (rows[0], rows[-1]):
        edge = "low" if best == rows[0] else "high"
        candidate = neighbour(best["lr"], edge)
        if candidate in rates:
            next_lr = candidate
        else:
            unresolved = True
    final = best is not None and edge is None
    return dict(model=model, arm=arm, tested=[r["lr"] for r in rows],
                best_lr=best["lr"] if best else None, best_cell=best["cell"] if best else None,
                extend=edge, extend_lr=next_lr, unresolved_boundary=unresolved,
                complete=final, final=final, missing=missing, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("arm", choices=INITIAL)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = decide(args.grid, args.model, args.arm)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
