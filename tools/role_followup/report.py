"""Aggregate matched contrasts, always pairing on the original sites."""
from collections import defaultdict
import gzip
import json

import numpy as np

if __package__:
    from . import score, sources, panel, delta
else:
    import score, sources, panel, delta

SEED, B = 20261227, 20_000


def save(path, obj):
    data = (json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)
    temp.replace(path)


def load(path):
    blob = path.read_bytes()
    return json.loads(gzip.decompress(blob) if path.suffix == ".gz" else blob)


def family_means(pairs, values, keep):
    parents = defaultdict(list)
    for p, val, ok in zip(pairs, values, keep, strict=True):
        if ok:
            parents[p["family_id"], p["parent_id"]].append(val)
    fam = defaultdict(list)
    for (f, _), sites in parents.items():
        fam[f].append(np.mean(sites))
    return {k: float(np.mean(v)) for k, v in sorted(fam.items())}


def interval(families):
    x = np.array(list(families.values()))
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Too few families or nonfinite contrast")
    draws = np.random.default_rng(SEED).choice(x, (B, len(x))).mean(axis=1)
    return dict(mean=float(x.mean()), ci95=np.quantile(draws, [.025, .975]).tolist(),
                families=families)


def paired(pairs, left, right):
    masks = dict(full=[True] * len(pairs),
                 equal_exposure=[p["exposures"][0] == p["exposures"][1] for p in pairs],
                 neither_second=[not p["second_operand_candidate"] for p in pairs])
    return {subset: {k: interval(family_means(pairs, left[k] - right[k], keep)) for k in left}
            for subset, keep in masks.items()}


def macro(results):
    # Average the fixed checkpoints first. Shared families are resampled once.
    out = {}
    for subset, measures in results[0].items():
        out[subset] = {}
        for k, first in measures.items():
            fs = first["families"]
            cells = [r[subset][k]["families"] for r in results]
            if any(c.keys() != fs.keys() for c in cells):
                raise ValueError("Family support differs across checkpoints")
            out[subset][k] = interval({f: float(np.mean([c[f] for c in cells])) for f in fs})
    return out


def behavior_gap(rows, muon, adamw):
    diff = 100 * (np.asarray(muon, dtype=float) - np.asarray(adamw, dtype=float))
    return interval(family_means(rows, diff, [True] * len(rows)))


def summarize(root, protocol, sample):
    packet = root / "packet"
    pairs = sample["pairs"]
    groups = {}
    probes = {name: list(panel.rows(root / "vt" / f"probe_{name}.jsonl")) for name in ("M", "G1", "G2")}
    contrasts = dict(muon_minus_adamw=("all", "none"), p0_minus_p1=("spectral_p0", "spectral_p1"),
                     p0_minus_half=("spectral_p0", "spectral_p05"), half_minus_p1=("spectral_p05", "spectral_p1"))
    for group in sources.GROUPS:
        per_arm, values, valid = {}, {}, {}
        target = packet / group
        for arm in sources.arms(group):
            rec = load(target / (arm + ".json.gz"))
            if (rec["protocol"] != protocol or rec["group"] != group or rec["arm"] != arm
                    or rec["site_ids"] != [p["id"] for p in pairs]):
                raise ValueError(f"Panel mismatch {group}/{arm}")
            metric = values[arm] = score.metrics(rec["logps"])
            behavior, valid[arm] = {}, {}
            for key in ("M", "G1", "G2"):
                rows = rec["generation"][key]
                if [r["id"] for r in rows] != [r["id"] for r in probes[key]]:
                    raise ValueError(f"Wrong generation panel {group}/{arm}/{key}")
                valid[arm][key] = [r["valid"] for r in rows]
                behavior[key] = {k: 100 * float(np.mean([r[k] for r in rows]))
                                 for k in ("valid", "answer", "exact")}
            means = {k: float(np.mean(list(family_means(pairs, v, [True]*len(pairs)).values())))
                     for k, v in metric.items()}
            per_arm[arm] = dict(behavior_pct=behavior, **means)
        diff = {k: paired(pairs, values[l], values[r]) for k, (l, r) in contrasts.items() if l in values}
        update = load(target / "delta.json.gz")
        if (update["protocol"] != protocol or update["group"] != group or
                [r["id"] for r in update["records"]] != [r["id"] for r in panel.rows(root / "vt/probe_M.jsonl")]):
            raise ValueError(f"Wrong update panel {group}")
        gaps = {k: behavior_gap(rows, valid["all"][k], valid["none"][k]) for k, rows in probes.items()}
        groups[group] = dict(arms=per_arm, contrasts=diff, delta_fit=delta.summarize(update["records"]),
                             base_revision_known=update["base_revision_known"], valid_gap_pp=gaps,
                             gap_pp=gaps["G2"]["mean"])
    aggregates = {k: macro([g["contrasts"][k] for g in groups.values() if k in g["contrasts"]])
                  for k in contrasts}
    d = {k: v["delta_fit"]["two_component"]["delta_kappa"] for k, v in groups.items()
         if v["base_revision_known"]}
    counts = dict(verified_delta_pairs=len(d), positive_delta=sum(x > 0 for x in d.values()),
                  positive_delta_and_negative_gap=sum(x > 0 and groups[k]["gap_pp"] < 0 for k, x in d.items()))
    save(packet / "summary.json", dict(protocol=protocol, bootstrap=dict(unit="family", seed=SEED, draws=B),
                                       coverage=sample["flow"], groups=groups, macro=aggregates,
                                       descriptive_counts=counts))
    lines = ["# Fixed one-pass endpoints, k0-o21", "",
             "Paired family bootstrap, conditional on this training block. "
             "Positive attraction means relative log odds shift toward the value in the name's training role. "
             "This need not flip either ranking or outweigh the correct value.", "",
             "| Group | Muon minus AdamW attraction [95% CI] | p0 minus p1 | G2 gap (pp) | Δκ |",
             "|---|---:|---:|---:|---:|"]
    for name, g in groups.items():
        c = g["contrasts"]
        a = c["muon_minus_adamw"]["full"]["attraction"]
        lo, hi = a["ci95"]
        p = f"{c['p0_minus_p1']['full']['attraction']['mean']:+.4f}" if "p0_minus_p1" in c else "n/a"
        dk = g["delta_fit"]["two_component"]["delta_kappa"]
        flag = "" if g["base_revision_known"] else " (exploratory)"
        lines.append(f"| {name} | {a['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}] | {p} | "
                     f"{g['gap_pp']:+.2f} | {dk:+.4f}{flag} |")
    for key, v in aggregates.items():
        a = v["full"]["attraction"]
        lo, hi = a["ci95"]
        p = v["full"]["preference"]
        l, h = p["ci95"]
        lines += ["", f"Macro {key} attraction {a['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}], "
                  f"rank preference {p['mean']:+.4f} [{l:+.4f}, {h:+.4f}]"]
    lines += ["", "Δκ is a descriptive projection on training anchors. The two 130M exports lack "
              "base revision provenance. Spectral arms use their archived learning rates, at step 682."]
    (packet / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
