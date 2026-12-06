"""Final-step component-arm readings: top tier and all tiers, official check, per probe.

Same estimator as extract2.py / prep_igsm_tiers.py -- per probe, the official-check accuracy of the
most frequent tier (level 0) as the mean over the FAMILIES of that level, then the all-tier figure as
the mean over levels of each level's family mean. Family-unweighted, deliberately: a family with more
items must not pull the arm's reading toward its own difficulty.

This copy only differs from extract2.py in normalising the path separator, so that it gives the same
keys when run on Windows as on Linux.

Usage: py -I extract2_portable.py <root containing reports/RR_E4F_20261121>
"""
import json, glob, os, sys

ROOT = sys.argv[1]
out = {}
for camp in sorted(glob.glob(f"{ROOT}/reports/RR_E4F_20261121/igsm/*/components/*")):
    if not os.path.isfile(f"{camp}/CAMPAIGN.json"):
        continue
    parts_p = camp.replace("\\", "/").rstrip("/").split("/")
    size, block = parts_p[-3], parts_p[-1]
    for f in sorted(glob.glob(f"{camp}/evaluations/*/step0682/COMPLETE.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        parts = d["cell"].split("-")
        src, arm = parts[3], "-".join(parts[4:-2])
        s, rec = d["summaries"], {}
        for probe in ("M", "G1", "G2"):
            fam = s[probe]["family"]
            top = [x for x in fam.values() if x["level"] == 0]
            rec[probe + "_top"] = 100.0 * sum(x["official"] for x in top) / len(top)
            per = []
            for lv in range(4):
                v = [x for x in fam.values() if x["level"] == lv]
                if v:
                    per.append(100.0 * sum(x["official"] for x in v) / len(v))
            rec[probe + "_all"] = sum(per) / len(per)
            rec[probe + "_tiers"] = [round(p, 4) for p in per]
            rec[probe + "_items"] = sum(x["n"] for x in fam.values())
        rec["train_nll"] = sum(x["gold_nll"] for x in s["M"]["family"].values()) / len(s["M"]["family"])
        out[f"{size}/{block}/{src}/{arm}"] = rec
print(json.dumps(out))
