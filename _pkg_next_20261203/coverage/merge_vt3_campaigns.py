"""Build a single analysis view over several v3 coverage campaigns, for a combined-world reading.

Why this is needed. vt3_analyze.py takes one --campaign and locates every evaluation under that
campaign's single "eval_root". The 130M top-up adds worlds 3-5 as a separate campaign, so without a
merged view the analyzer sees three worlds, not six, and silently reports the three-block result --
`worlds` is derived from whatever cells it finds, so there is no error to notice.

What it does. Writes a new directory containing a combined CAMPAIGN.json and an eval_root of
symlinks to each source campaign's evaluation directories. Nothing is copied, and no registered
file is modified or moved.

What it refuses to do. The merge is only legitimate if the campaigns are the same study, scale and
source at the same learning rates: merging an AdamW-source campaign with a Muon-source one, or two
campaigns at different rates, would silently produce a reading that is not the protocol's. The two
130M sources carry *different* rates by design (A: AdamW 1e-4 / Muon 1e-3; M: AdamW 3e-5 /
Muon 3e-4), so this is the exact mistake that is easy to make here. Each is checked and refused.

    python -I merge_vt3_campaigns.py --out <dir> <campaign.json> <campaign.json> [...]
    python -I vt3_analyze.py --campaign <dir>/CAMPAIGN.json --rescore <code>/vt_rescore.py --out r.md
"""
import argparse
import json
import os
from pathlib import Path

# Fields that must agree across campaigns for the merge to mean anything.
MUST_MATCH = ("study", "task", "size", "evaluator")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("campaigns", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="merge even if some cells have no evaluation directory yet")
    args = ap.parse_args()

    if len(args.campaigns) < 2:
        raise SystemExit("give at least two campaigns to merge")
    if args.out.exists():
        raise SystemExit("refusing to overwrite %s" % args.out)

    camps = []
    for p in args.campaigns:
        if not p.is_file():
            raise SystemExit("not a file: %s" % p)
        camps.append((p, json.loads(p.read_text(encoding="utf-8"))))

    # --- the checks that make a merge legitimate -------------------------------------------------
    base_path, base = camps[0]
    for p, c in camps[1:]:
        for k in MUST_MATCH:
            if c.get(k) != base.get(k):
                raise SystemExit("REFUSED: %s differs -- %s has %r, %s has %r"
                                 % (k, base_path, base.get(k), p, c.get(k)))

    sources = {s for _, c in camps for s in {x["source"] for x in c["cells"]}}
    if len(sources) != 1:
        raise SystemExit("REFUSED: these campaigns mix sources %s. A v3 reading pairs AdamW against "
                         "Muon within one source; merging sources would compare across base models."
                         % sorted(sources))

    rates = {}
    for p, c in camps:
        for x in c["cells"]:
            key = (x["source"], x["optimizer"])
            rates.setdefault(key, {}).setdefault(x["main_lr"], []).append(str(p))
    for key, by_lr in sorted(rates.items()):
        if len(by_lr) > 1:
            detail = "; ".join("%g in %s" % (lr, ", ".join(sorted(set(v)))) for lr, v in by_lr.items())
            raise SystemExit("REFUSED: %s/%s runs at more than one learning rate -- %s. The two "
                             "130M sources carry different rates by design; do not merge across them."
                             % (key[0], key[1], detail))

    cells, seen, links = [], {}, []
    for p, c in camps:
        root = Path(c["eval_root"])
        for x in c["cells"]:
            if x["id"] in seen:
                raise SystemExit("REFUSED: cell id %s appears in both %s and %s"
                                 % (x["id"], seen[x["id"]], p))
            seen[x["id"]] = p
            cells.append(x)
            links.append((x["id"], root / x["id"]))

    missing = [cid for cid, src in links if not src.is_dir()]
    if missing and not args.allow_incomplete:
        raise SystemExit("REFUSED: %d cells have no evaluation directory yet (e.g. %s). Wait for the "
                         "runs, or pass --allow-incomplete to merge anyway."
                         % (len(missing), missing[0]))

    # --- write the view --------------------------------------------------------------------------
    ev = args.out / "evaluations"
    ev.mkdir(parents=True)
    linked = 0
    for cid, src in links:
        if src.is_dir():
            os.symlink(src, ev / cid)
            linked += 1

    merged = dict(base)
    merged["cells"] = cells
    merged["units"] = [u for _, c in camps for u in c.get("units", [])]
    merged["eval_root"] = str(ev.resolve())
    merged["report_root"] = str(args.out.resolve())
    merged["status"] = "analysis_view_not_a_registered_campaign"
    merged["merged_from"] = [{"campaign": str(p.resolve()),
                              "sha256_of_source": None,
                              "cells": len(c["cells"]),
                              "worlds": sorted({x["world"] for x in c["cells"]})}
                             for p, c in camps]
    merged["merge_note"] = (
        "Analysis view built by merge_vt3_campaigns.py. NOT a registered campaign: it is not gated, "
        "nothing may be run from it, and no registered file was modified to create it. The "
        "evaluations directory holds symlinks to the source campaigns' own evaluation directories.")
    merged.pop("gate_path", None)

    (args.out / "CAMPAIGN.json").write_text(
        json.dumps(merged, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    worlds = sorted({x["world"] for x in cells})
    print("merged %d campaigns -> %s" % (len(camps), args.out))
    print("  study   : %s   size: %s   source: %s" % (base.get("study"), base.get("size"),
                                                      sorted(sources)[0]))
    print("  cells   : %d   evaluation dirs linked: %d%s"
          % (len(cells), linked, "" if not missing else "   (%d still missing)" % len(missing)))
    print("  worlds  : %s" % worlds)
    print("  regimes : %s" % sorted({x["regime"] for x in cells}))
    print("  rates   : %s" % {"%s/%s" % k: list(v)[0] for k, v in sorted(rates.items())})
    print()
    print("Read it with the UNMODIFIED analyzer (it carries the pre-registered EQUIV = 0.29):")
    print("  python -I vt3_analyze.py --campaign %s/CAMPAIGN.json \\" % args.out)
    print("      --rescore <code-dir>/vt_rescore.py --out VT3_RESULTS_%dworlds.md" % len(worlds))


if __name__ == "__main__":
    main()
