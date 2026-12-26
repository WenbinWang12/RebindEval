"""Audit the OSU 20261226 run and compute paired, fixed-update family intervals.

Run with --root .../runs/role_gradient_decomp_20261226 --out /path/to/osu.json.
Only completed, internally consistent tasks enter the report. The wide Gram
arrays have no embedded IDs, so the schedule and both passes' logs are required.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import paired_kappa as pk
else:
    import paired_kappa as pk


MIXED = "mixed_first512"
LEVELS = {f"same_level_{i}_frequency_{f}": i for i, f in enumerate((10240, 512, 128, 32))}
K0 = "schedule_k0_s20261021.jsonl"
K0_SHA = "7832b23b7d44528690868634b713dac46029d975cc6568fe00b42b5859c825b8"
TRAIN_SHA = "62c52831a086666c6bc04c20c60ebacb541c821cff9777aa9aacb00b752fef03"


def require(ok, why):
    if not ok:
        raise ValueError(why)


@lru_cache(maxsize=5)
def schedule(directory, filename):
    data = (directory / filename).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    lines = data.splitlines()
    require(len(lines) == 43648, "unexpected schedule length")
    if filename == K0:
        require(digest == K0_SHA, "unexpected k0 schedule hash")
        rows = [json.loads(s) for s in lines]
    else:
        rows = [json.loads(s) for s in lines[:32]]
        original, _ = schedule(directory, K0)
        require(all(r == original[r["position"]] for r in rows), "reordered schedule mismatch")
    return rows, digest


def verify_log(log, label, condition, ids, update):
    require(log.count(" START gpu=") == log.count(" COMPLETE gpu=") == 1
            and log.count(f"label={label} condition={condition}") == 2,
            "incomplete or conflicting run markers")
    observed = [s for s in log.splitlines() if s.startswith(("decomp ", "update ", "row "))]
    expected = [f"{stage} {i}/{len(batch)} {rid}"
                for stage, batch in (("decomp", ids), ("update", update), ("row", ids))
                for i, rid in enumerate(batch, 1)]
    require(observed == expected, "misordered, incomplete or conflicting gradient logs")


def verify_summary(summary, full):
    require(summary["n_questions"] == full["n_rows"], "summary length mismatch")
    for key, name in zip(pk.WIDE, pk.DIRECTIONS):
        ref = summary["directions"][key]["question_pooled_two_component"]
        fit = full["directions"][name]
        a = [ref[k] for k in ("shared_coefficient", "pair_coefficient", "kappa_hat", "gram_condition")]
        b = [fit["shared"], fit["pair"], fit["kappa_hat"], full["gram_condition"]]
        require(np.allclose(a, b, atol=1e-10, rtol=1e-7), f"pooled estimate mismatch for {key}")


def analyze(root, folder):
    condition, label = folder.parent.name, folder.name
    hashes = {}

    def load(name):
        raw = (folder / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        return raw.decode() if name == "run.log" else json.loads(raw)

    status = load("final_status.json")
    require(status["status"] == "completed", f"status {status['status']}")
    job = load("job.json")
    require(all(r["condition"] == condition and r["label"] == label for r in (status, job)),
            "inconsistent task labels")
    if condition == MIXED:
        n, u, filename = 512, 32, K0
    else:
        n, u, filename = 24, 8, f"schedule_same_level_{LEVELS[condition]}_k0_s20261021.jsonl"
    require((job["decomp_n"], job["update_n"]) == (n, u), "unexpected OSU sample sizes")
    d, w = load("decomp/manifest.json"), load("wide/manifest.json")
    require(d["checkpoint"] == w["checkpoint"]
            and Path(d["checkpoint"]).name == job["model_dir"] == label.replace("1p2b", "1.2b")
            and w["n_questions"] == n and w["seed"] == d["seed"] == pk.SEED
            and d["decomposition"] == w["decomposition"] and d["max_length"] == 512
            and d["train_sha256"] == TRAIN_SHA, "inconsistent model or decomposition protocol")
    require(d["schedule"] == w["schedule"] == job["schedule"]
            and Path(d["schedule"]).name == filename
            and Path(w["direction_components"]).parts[-5:] ==
            ("results", condition, label, "decomp", "components.pt"), "wrong direction or schedule")
    events, sha = schedule(root / "input/schedules", filename)
    require(d["block_check"]["schedule_sha256"] == sha, "schedule hash mismatch")
    rows, update = events[:n], events[n:n + u]
    ids, upd = [r["id"] for r in rows], [r["id"] for r in update]
    require(ids == d["decomp_ids"] and upd == d["update_ids"], "schedule/manifest order mismatch")
    verify_log(load("run.log"), label, condition, ids, upd)
    families = np.array([r["family_id"] for r in rows])
    if condition != MIXED:
        require(all(r["level"] == LEVELS[condition] for r in rows + update)
                and len(set(families)) == 4 and set(Counter(families).values()) == {6}
                and Counter(r["family_id"] for r in update) == {f: 2 for f in families},
                "invalid single-level family allocation")

    raw = load("wide/per_question_gram.json")
    x = np.asarray([raw[k] for k in pk.WIDE], dtype=float)
    require(x.shape == (5, n, 9) and np.isfinite(x).all()
            and np.allclose(x[:, :, :6], x[:1, :, :6], rtol=1e-7, atol=0), "invalid Gram arrays")
    x = x.transpose(1, 0, 2)
    full = pk.paired(x, families)
    verify_summary(load("wide/summary.json"), full)
    parents = {r["parent_id"] for r in update}
    keep = np.array([r["parent_id"] not in parents for r in rows])
    clean = pk.paired(x[keep], families[keep]) if not keep.all() else full
    return dict(checkpoint=label, condition=condition, n_decomposition=n, n_update=u,
                source_sha256=hashes, schedule_sha256=sha, levels=dict(Counter(r["level"] for r in rows)),
                unique_decomp_ids=len(set(ids)), unique_update_ids=len(set(upd)),
                overlap_ids=sorted(set(ids) & set(upd)),
                overlap_parents=sorted(parents & {r["parent_id"] for r in rows}),
                excluded_ids=[rid for rid, valid in zip(ids, keep) if not valid],
                full=full, parent_disjoint=clean)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    results, skipped = {}, {}
    root = args.root / "results"
    for folder in sorted(root.glob("*/*")):
        if not folder.is_dir():
            continue
        key = folder.relative_to(root).as_posix()
        try:
            task = analyze(args.root, folder)
            json.dumps(task, allow_nan=False)
            results[key] = task
            c = task["parent_disjoint"]["contrasts"][0]
            print(key, "parent-disjoint NS5 - Adam proxy", c["delta_kappa"], c["ci95"])
        except Exception as exc:
            skipped[key] = f"{type(exc).__name__}: {exc}"
            print("SKIP", key, skipped[key])
    report = dict(protocol="OSU k0-o21 only, mixed 512+32 or single level 24+8. Separate from auxiliary.",
                  fit="pooled_gram/two_component", draws=pk.DRAWS, seed=pk.SEED,
                  bootstrap="paired family percentile, fixed direction. Four-family intervals are descriptive.",
                  results=results, skipped=skipped)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("verified", len(results), "skipped", len(skipped))
    if not results:
        raise SystemExit("No verifiable completed tasks")


if __name__ == "__main__":
    main()
