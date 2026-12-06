"""Merge dw_means_extract.py output into the paper's figs/data/dw_followups.json (2026-12-06).

prep_dw.py builds that file from the DW_SPECTRA.json / DW_SIGMA.npz files themselves, which are on the servers.
dw_means_extract.py reads the same files there and prints only what the paper uses; this merges its output into the
paper file in prep_dw.py's schema and with prep_dw.py's rule: a run already on file must agree, and a run delivered
without singular values keeps the spectrum of an earlier delivery.

Usage: python -I dw_merge_followups.py <paper dir> <extract.json> [<extract.json> ...]
Prints what was added, what agreed and what differed; writes nothing if anything differs.
"""
import json
import re
import sys
from pathlib import Path

PAPER, SRCS = Path(sys.argv[1]), sys.argv[2:]
OUT = PAPER / "figs" / "data" / "dw_followups.json"
NAME = re.compile(r"rrvtp-(1p2b|130m|300m|520m)-(A|M)-(adamw|muon)-lr[0-9e.-]+-p(\d)-(k\d-o\d+)")

recs = {r["run"]: r for r in json.load(open(OUT))}
added, agreed, differ = [], 0, []
for src in SRCS:
    for key, v in json.load(open(src)).items():
        run = key.split("/")[-1]
        m = NAME.fullmatch(run)
        if not m:
            differ.append("%s: name not understood" % run)
            continue
        assert v["hidden_matrices"] == 7 * v["layers"] == 224, run
        rec = {"run": run, "scale": m[1].replace("1p2b", "1.2b"), "source": m[2], "optimizer": m[3],
               "epochs": int(m[4]), "block": m[5], "step": v["step"],
               "effective_rank_frac": v["effective_rank_frac"], "E16": v["E16"],
               "stable_rank": v["stable_rank"], "rel_size": v["rel_size"],
               "median_sigma_ratio": v.get("median_sigma_ratio")}
        old = recs.get(run)
        if old:
            for k in ("scale", "source", "optimizer", "epochs", "block", "step"):
                if old[k] != rec[k]:
                    differ.append("%s: %s %r != %r" % (run, k, old[k], rec[k]))
            for k in ("effective_rank_frac", "E16", "stable_rank", "rel_size"):
                if abs(old[k] - rec[k]) > 1e-12:
                    differ.append("%s: %s %.12g != %.12g" % (run, k, old[k], rec[k]))
            if rec["median_sigma_ratio"] is None:
                rec["median_sigma_ratio"] = old["median_sigma_ratio"]
            agreed += 1
        else:
            added.append(run)
        recs[run] = rec
if differ:
    print(json.dumps({"status": "fail", "nothing_written": True, "problems": differ[:10]}, indent=1))
    raise SystemExit(1)
out = sorted(recs.values(), key=lambda r: r["run"])
with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    json.dump(out, f)
print(json.dumps({"status": "ok", "runs_now": len(out), "added": len(added), "agreed_with_existing": agreed,
                  "added_runs": sorted(added)[:6], "with_singular_values": sum(1 for r in out if r["median_sigma_ratio"])},
                 indent=1))
