"""Inventory every WUrbane repo: size, visibility, file kinds, and whether the project cites it."""
import json, os, re, collections
from huggingface_hub import HfApi
api = HfApi(endpoint="https://hf-mirror.com", token=os.environ["HF_TOKEN"])
GiB = 1 << 30
cited = json.load(open("_cited.json"))

rows = []
for rtype, lister in (("dataset", api.list_datasets), ("model", api.list_models)):
    for r in lister(author="WUrbane", limit=300):
        rid = str(r.id)
        try:
            info = api.repo_info(rid, repo_type=rtype, expand=["usedStorage"])
            size = getattr(info, "used_storage", 0) or 0
        except Exception:
            size = 0
        try:
            priv = api.repo_info(rid, repo_type=rtype).private
        except Exception:
            priv = None
        try:
            files = list(api.list_repo_files(rid, repo_type=rtype))
        except Exception:
            files = []
        kinds = collections.Counter()
        for f in files:
            if f.endswith(".safetensors"): kinds["safetensors"] += 1
            elif f.endswith(".pt"): kinds["pt"] += 1
            elif "/parts/" in f or re.search(r"\.part\d+$", f): kinds["parts"] += 1
            elif f.endswith(".zip") or f.endswith(".tar.gz"): kinds["archive"] += 1
            elif f.endswith(".json"): kinds["json"] += 1
        rows.append({"type": rtype, "id": rid, "bytes": size, "private": priv,
                     "files": len(files), "kinds": dict(kinds), "cited": cited.get(rid, 0)})
rows.sort(key=lambda r: -r["bytes"])
json.dump(rows, open("HF_INVENTORY.json", "w"), indent=1)

print("%-9s %-50s %9s %8s %7s %6s  %s" % ("type","repo","size","private","files","cited","content"))
for r in rows:
    k = r["kinds"]
    desc = ", ".join("%d %s" % (v, kk) for kk, v in sorted(k.items(), key=lambda x: -x[1])[:3]) or "-"
    print("%-9s %-50s %8.1fG %8s %7d %6d  %s"
          % (r["type"], r["id"], r["bytes"]/GiB, r["private"], r["files"], r["cited"], desc))
print()
print("TOTAL %.1f GiB over %d repos" % (sum(r["bytes"] for r in rows)/GiB, len(rows)))
pub = [r for r in rows if r["private"] is False]
print("public: %d repos, %.1f GiB" % (len(pub), sum(r["bytes"] for r in pub)/GiB))
