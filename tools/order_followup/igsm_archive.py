"""Audit selected iGSM endpoints from the two archived raw ZIPs, or rerun on released counts."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

if __package__:
    from .igsm import graph, classify, explicit_premises
else:
    from igsm import graph, classify, explicit_premises


SIZES = ("130m", "300m", "520m", "1.2b")
PROBES = ("M", "G1", "G2")
ARMS = ("adamw", "muon")
EVENTS = ("early", "outside_premise", "outside_other", "repeat", "unparsed", "incomplete", "content", "other")
METRICS = ("official", "topological", "gold", "accepted_non_gold",
           "accepted_flagged", "early_any_outcome", "fail_outside", *("fail_" + k for k in EVENTS))
KEYS = ("scale", "source", "rotation", "order_seed", "arm", "probe", "family", "tier")
ZIPS = ["MuonPaperData_20261125_igsm_main_jsonl_" + host + "_part1.zip"
        for host in ("a100", "h100h200")]
CELL = re.compile(r"rrsurf-(v4e1rr|v4e1|v5(?:300m|520m|1p2b))(?:-lr)?-([AM])-(adamw|muon)"
                  r"(?:-lr[0-9.e-]+)?-k(\d)-o(\d+)(?:-s)?")
SEED = 20261227


def check(condition, message):
    if not condition:
        raise ValueError(message)


def expected_blocks(scale, src):
    rotations = range(4) if (scale, src) == ("130m", "M") else (0, 2)
    seeds = (20261021, 20261022, 20261023) if scale == "130m" else (20261021, 20261022)
    return sorted(itertools.product(rotations, seeds))


def event_counts(official, topo, gold, first):
    return (official, topo, gold, official and not gold,
            official and first is not None, first == "early",
            not official and first in ("outside_premise", "outside_other"),
            *(not official and (first or "other") == event for event in EVENTS))


def read_counts(root):
    """Stream rows, rejecting partial panels or mismatched input metadata."""
    counts, digests, fingerprints = {}, {}, {}
    for name in ZIPS:
        path = root / name
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with ZipFile(path) as z:
            refs = {}
            for probe in PROBES:
                key, = (x for x in z.namelist() if x.endswith(f"/probe_{probe}.jsonl"))
                refs[probe] = ref = {}
                with z.open(key) as fh:
                    for line in fh:
                        row = json.loads(line)
                        rid = row["id"]
                        check(rid not in ref and row["probe"] == probe, rid)
                        g = graph(row["target"])
                        check(classify(g, row["target"]) == (True, True, None), rid)
                        ref[rid] = (row, g, hashlib.sha256(row["prompt"].encode()).hexdigest(),
                                    explicit_premises(row["problem"]))
                check(len(ref) == (576 if probe == "G2" else 256), key)
                sig = hashlib.sha256(z.read(key)).hexdigest()
                check(fingerprints.setdefault(probe, sig) == sig, f"Different {probe} datasets")
            for key in sorted(z.namelist()):
                p = Path(key)
                if p.name not in ("M.jsonl", "G1.jsonl", "G2.jsonl"):
                    continue
                match = CELL.fullmatch(p.parts[-3])
                check(match and p.parts[-2] == "step0682", key)
                run, src, arm, k, order = match.groups()
                if (run, src) == ("v4e1", "A"):
                    continue  # Table 2 used the six updated-LR reruns, not the older 12.
                scale = "130m" if run.startswith("v4") else run[2:].replace("1p2b", "1.2b")
                rotation, seed = int(k), 20261000 + int(order)
                probe = p.stem
                check((rotation, seed) in expected_blocks(scale, src), key)
                ref = refs[probe]
                seen, units, groups = set(), Counter(), {}
                with z.open(key) as fh:
                    for line in fh:
                        x = json.loads(line)
                        rid = x["id"]
                        row, g, sha, premises = ref[rid]
                        check(rid not in seen and sha == x["prompt_sha256"], rid)
                        seen.add(rid)
                        check(all(x[u] == row[u] for u in ("family_id", "parent_id", "tier",
                                                           "probe", "probe_unit")), rid)
                        check((x["source"], x["optimizer"], x["rotation"], x["order_seed"],
                               x["step"], x["gold_answer"], x["probe"], x["level"]) ==
                              (src, arm, rotation, seed, 682, row["answer"], probe,
                               (row["tier"] + rotation) % 4), key)
                        units[x["probe_unit"]] += 1
                        check(type(x["official_solution_correct"]) is bool, rid)
                        result = event_counts(x["official_solution_correct"],
                                              *classify(g, x["generated_text"], premises))
                        group = (scale, src, rotation, seed, arm, probe, row["family_id"], row["tier"])
                        c = groups.setdefault(group, [0] * (1 + len(METRICS)))
                        c[0] += 1
                        for i, v in enumerate(result, 1):
                            c[i] += v
                check(seen == ref.keys() and len(groups) == 16 and not groups.keys() & counts.keys(), key)
                check(set(units.values()) == ({8} if probe == "G2" else {16}), key)
                counts.update(groups)
    check(len(counts) == 42 * 2 * 3 * 16, "Missing cells")
    return counts, dict(archives=digests, probes=fingerprints)


def write_csv(path, names, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(names)
        w.writerows(rows)


def read_csv(path):
    out = {}
    with path.open(encoding="utf-8") as f:
        rows = csv.reader(f)
        check(next(rows) == [*KEYS, "n", *METRICS], "Unexpected count columns")
        for row in rows:
            key = tuple(int(v) if i in (2, 3, 7) else v for i, v in enumerate(row[:8]))
            check(key not in out, "Duplicate cell")
            out[key] = list(map(int, row[8:]))
    check(len(out) == 42 * 2 * 3 * 16, "Missing counts")
    return out


def summarize(counts, out, reference=None, draws=10000):
    """Equal tiers, equal blocks, unit-weighted within tier. Resample whole families and blocks."""
    families = sorted({(k[7], k[6]) for k in counts})
    check([t for t, f in families] == [t for t in range(4) for _ in range(4)], "Unexpected families")
    rng = np.random.default_rng(SEED)
    fw = rng.multinomial(4, [.25] * 4, size=(draws, 4))
    fw = np.concatenate([np.ones((1, 4, 4)), fw])
    stats, contrasts, deltas = [], [], []
    macro = np.zeros((len(PROBES), 2, draws + 1, len(METRICS)))
    for scale, src in itertools.product(SIZES, "AM"):
        blocks = expected_blocks(scale, src)
        n = len(blocks)
        bw = np.vstack([np.ones(n), rng.multinomial(n, [1/n] * n, size=draws)]) / n
        gaps = {}
        for pi, probe in enumerate(PROBES):
            arms = []
            for arm in ARMS:
                rows = np.asarray([[counts[scale, src, k, o, arm, probe, f, t] for t, f in families]
                                   for k, o in blocks], dtype=float).reshape(n, 4, 4, -1)
                check(np.all(rows[..., 1] + rows[..., -len(EVENTS):].sum(axis=-1) ==
                             rows[..., 0]), "Nonexhaustive failure breakdown")
                check(np.all(rows[..., 0] == rows[0, ..., 0]), "Panel size varies across blocks")
                tiers = rows.sum(2)
                rates = tiers[..., 1:] / tiers[..., :1] * 100
                if reference:
                    target = reference["/".join([scale, src, probe, arm, "official"])]
                    np.testing.assert_allclose(rates[:, :, 0].mean(), target["all"], rtol=0, atol=1e-9)
                    by_level = np.stack([np.roll(a[:, 0], k) for a, (k, _) in zip(rates, blocks)])
                    np.testing.assert_allclose(by_level.mean(0), target["tiers"], rtol=0, atol=1e-9)
                    check(target["blocks"] == n, "Wrong block count")
                # Denominator varies by sampled family, but not by training block.
                den = np.einsum("dtf,tf->dt", fw, rows[0, :, :, 0])
                weights = fw / den[:, :, None] / 4
                # Shared-family, fixed-block macro. Never treat eight settings as independent replicates.
                macro[pi, len(arms)] += (weights.reshape(draws + 1, 16) @
                    rows[..., 1:].mean(axis=0).reshape(16, len(METRICS))) * 100 / (len(SIZES) * 2)
                by_family = np.einsum("db,dtf->dbtf", bw, weights)
                values = by_family.reshape(draws + 1, -1) @ rows[..., 1:].reshape(-1, len(METRICS)) * 100
                np.testing.assert_allclose(values[0], rates.mean(axis=(0, 1)), atol=1e-10)
                stats.append([scale, src, probe, arm, n, int(rows[..., 0].sum()), *values[0]])
                arms.append(values)
            gaps[probe] = arms[1] - arms[0]
        gaps["G2_minus_G1"] = gaps["G2"] - gaps["G1"]
        for probe, v in gaps.items():
            lo, hi = np.quantile(v[1:], [.025, .975], axis=0)
            for col, key in enumerate(METRICS):
                contrasts.append([scale, src, probe, key, v[0,col], lo[col], hi[col]])
            deltas.append([scale, src, probe, *v[0]])
    write_csv(out / "rates.csv", ["scale", "source", "probe", "optimizer", "blocks", "n", *METRICS], stats)
    write_csv(out / "paired.csv", ["scale", "source", "probe", "metric", "delta_pp", "lo", "hi"], contrasts)
    write_csv(out / "gaps.csv", ["scale", "source", "probe", *METRICS], deltas)
    macro_rows = []
    for probe, (a, m) in zip((*PROBES, "G2_minus_G1"), [*macro, macro[2] - macro[1]], strict=True):
        z = m - a
        lo, hi = np.quantile(z[1:], [.025, .975], axis=0)
        for j, key in enumerate(METRICS):
            macro_rows.append([probe, key, a[0,j], m[0,j], z[0,j], lo[j], hi[j]])
    write_csv(out / "macro.csv", ["probe", "metric", "adamw", "muon", "delta_pp", "lo", "hi"], macro_rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, help="Directory containing the two main ZIP files")
    ap.add_argument("--reference", type=Path, help="Paper igsm_scorings.json for validation")
    ap.add_argument("--out", type=Path, default=Path("results/order_followup_20261227/igsm"))
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.raw:
        counts, meta = read_counts(args.raw)
        meta.update(draws=10000, seed=SEED, rows=sum(v[0] for v in counts.values()))
        write_csv(out / "counts.csv", [*KEYS, "n", *METRICS], [(*k, *v) for k,v in sorted(counts.items())])
        (out / "inputs.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    counts = read_csv(out / "counts.csv")
    ref = json.loads(args.reference.read_bytes()) if args.reference else None
    summarize(counts, out, ref)
    print("iGSM outputs", sum(v[0] for v in counts.values()), "reference checked", bool(ref))


if __name__ == "__main__":
    main()
