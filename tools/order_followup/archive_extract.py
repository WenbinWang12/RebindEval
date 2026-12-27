"""Read saved VarTrace outputs (including ZIP files) and retain only anonymous family counts.

CPU only. The extractor never generates answers or copies model weights. The paired analysis
in archive_report.py accepts the union of any number of independently collected shards.
"""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import zipfile
from collections import defaultdict

if __package__:
    from . import order
else:
    import order

FAMILIES = tuple(f"vt{i:02d}" for i in range(16))
PANELS = ("M", "G1", "G2")
SIZES = ("130m", "300m", "520m", "1p2b")
BLOCKS = ("k0-o21", "k0-o22", "k2-o21", "k2-o22")
SHARE = {"none": 0, "q": 1/16, "k": 1/16, "v": 1/16, "o": 1/16, "qk": 1/8, "vo": 1/8,
         "attn": 1/4, "gate": 1/4, "up": 1/4, "down": 1/4, "ffn_every3": 33/128,
         "even_layers": 1/2, "attn_down": 1/2, "gate_up": 1/2, "ffn": 3/4,
         "vo_ffn": 7/8, "all": 1}
FITS = Path("analysis/vartrace_equal_fit_reading_20261217")
OPEN = Path("analysis/open_weight_vartrace_12_reading_20261217")
FIELDS = (*order.FIELDS, "no_lines", "any_early", "any_unknown",
          "valid_any_early", "valid_no_lines", "valid_flag_disagrees")


def tab(path):
    with path.open(encoding="utf-8-sig", newline="") as inp:
        return list(csv.DictReader(inp))


def setting(row):
    return row["scale"].lower().replace(".", "p"), row["pretraining"][0], row["block"], row["optimizer"]


def e1(size, src, block, arm, lr):
    prefix = "lr-" if block == "k0-o22" else ""
    return f"rrvt1-{size}-{prefix}{src}-{arm}-lr{float(lr):.0e}-{block}".replace("e-0", "e-")


def e4f(size, src, block, arm):
    return f"e4f-vt-{size}-{src}-{arm}-{block}"


def needed(crossings):
    req = set()
    for row in tab(crossings):
        size, src, block, arm = setting(row)
        key = e1(size, src, block, arm, row["selected_lr"])
        for step in {682, int(row["step_before"]), int(row["step_after"])}:
            for panel in PANELS if step == 682 else PANELS[1:]:
                req.add((key, step, panel))
    for size in SIZES:
        for src in "AM":
            for block in BLOCKS:
                if size == "1p2b" and block == "k0-o22":
                    continue
                for arm in SHARE:
                    req.add((e4f(size, src, block, arm), 682, "G2"))
    return req


def records(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def probes(vt):
    corpus = {}
    for panel in PANELS:
        rows = records((vt/f"probe_{panel}.jsonl").read_bytes())
        index = {r["id"]: r for r in rows}
        assert len(rows) == len(index) == (768 if panel == "G2" else 256)
        assert {r["family_id"] for r in rows} == set(FAMILIES)
        corpus[panel] = index
    return corpus


def count(records, reference, step, block, src=None):
    by_family = defaultdict(list)
    ids = set()
    for r in records:
        q = reference[r["id"]]
        if r["id"] in ids or any(q[k] != r[k] for k in ("family_id", "parent_id")):
            raise ValueError(f"ID or metadata mismatch {r['id']}")
        if int(r["gold_answer"]) != q["answer"]:
            raise ValueError(f"Gold mismatch {r['id']}")
        if "step" in r and (int(r["step"]) != step or r["rotation"] != int(block[1])
                            or int(r["order_seed"]) % 100 != int(block[-2:]) or r["source"] != src):
            raise ValueError(f"Different run {r['id']}")
        ids.add(r["id"])
        text = r["generated_text"]
        walk = order.walk(q, text)
        ans = order.ANSWER.search(text)
        valid = walk["first"] is None and ans is not None and int(ans.group(1)) == q["answer"]
        by_family[q["family_id"]].append((walk, valid, r.get("valid", valid) != valid))
    if ids != set(reference):
        raise ValueError("Incomplete panel")
    counts = []
    for fam in FAMILIES:
        walks, flags, errors = zip(*by_family[fam])
        c = order.tally(walks, flags)
        c["valid_flag_disagrees"] = sum(errors)
        for k in FIELDS[len(order.FIELDS):-1]:
            c[k] = 0
        for w, valid in zip(walks, flags):
            statuses = [l[1] for l in w["lines"]]
            c["no_lines"] += not statuses
            c["valid_no_lines"] += bool(valid and not statuses)
            c["any_early"] += "early" in statuses
            c["any_unknown"] += "unknown" in statuses
            c["valid_any_early"] += bool(valid and "early" in statuses)
        assert c["valid"] + c["no_false_line_invalid"] + sum(c["first_"+s] for s in
                ("early", "unknown", "ready")) == c["n"]
        counts.append([c[k] for k in FIELDS])
    return counts


def open_panels(base, inputs):
    names = {r["cell"]:r["key"] for r in tab(inputs/"learning_rates.csv") if r["selected"] == "True"}
    for name, model in names.items():
        new = model in ("little5b", "olmo3p7b")
        root = base/("open_equalfit_recent_20261217/recent" if new else "open_adamw_vt_20261216")
        for block, fold in (("k0", "grid"), ("k2", "replicate")):
            for panel in PANELS:
                yield (name+"-"+block, 682, panel), root/fold/name/f"step0682_{panel}.jsonl"
    for r in tab(inputs/"trajectories.csv"):
        new = r["model"] in ("little5b", "olmo3p7b")
        root = base/("open_equalfit_recent_20261217/recent/fit" if new else "open_equalfit_20261217")
        for step in {int(r["left_step"]), int(r["right_step"])}:
            for panel in PANELS[1:]:
                yield (r["id"], step, panel), root/"runs"/r["id"]/f"step{step:04d}_{panel}.jsonl"


MEMBER = re.compile(r"/evaluations/([^/]+)/step(\d+)/(M|G1|G2)(?:\.lean)?\.jsonl$")


def collect(args):
    vt = probes(args.vt)
    req = needed(args.crossings)
    done = set()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf8") as stream:
        def add(key, blob, public=False):
            if key in done:
                return
            run, step, panel = key
            rows = records(blob)
            block = "" if public else run[-6:]
            src = None if public else re.search(r"-(A|M)-",run)[1]
            c = count(rows, vt[panel], step, block, src)
            payload = dict(key=key, sha256=hashlib.sha256(blob).hexdigest(),
                           fields=FIELDS, families=FAMILIES, counts=c)
            stream.write(json.dumps(payload,separators=(",",":"))+"\n")
            done.add(key)
            if len(done)%50 == 0:
                print(len(done),run,flush=True)
        if args.dose:
            for path in sorted(args.dose.glob("k*/predictions.jsonl")):
                data=path.read_bytes().splitlines(keepends=True)
                for panel in PANELS:
                    raw=b"".join(line for line in data if json.loads(line)["panel"]==panel)
                    add((path.parent.name,682,panel),raw,True)
        if args.open_reports:
            for key, path in open_panels(args.open_reports,args.open_inputs):
                if path.is_file():
                    add(key, path.read_bytes(), True)
        for root in args.raw:
            for pattern in ("**/evaluations/rrvt1-*","**/evaluations/e4f-vt-*"):
                for cell in sorted(root.glob(pattern)):
                    if not cell.is_dir():
                        continue
                    for run,step,panel in sorted(req-done):
                        if run != cell.name:
                            continue
                        for suffix in (".jsonl",".lean.jsonl"):
                            path = cell/f"step{step:04d}"/(panel+suffix)
                            if path.is_file():
                                add((run,step,panel),path.read_bytes())
                                break
        for root in args.zip_root:
            for path in sorted(root.rglob("*.zip")):
                if not zipfile.is_zipfile(path):
                    continue
                with zipfile.ZipFile(path) as z:
                    for name in z.namelist():
                        m = MEMBER.search(name)
                        if not m:
                            continue
                        key = (m[1],int(m[2]),m[3])
                        if key in req and key not in done:
                            add(key, z.read(name))
    print("panels",len(done),"Wen endpoints and crossing panels",len(req&done),"of",len(req))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--vt",type=Path,required=True)
    a.add_argument("--crossings",type=Path,default=FITS/"crossings.csv")
    a.add_argument("--raw",type=Path,action="append",default=[])
    a.add_argument("--zip-root",type=Path,action="append",default=[])
    a.add_argument("--open-reports",type=Path)
    a.add_argument("--dose",type=Path)
    a.add_argument("--open-inputs",type=Path,default=OPEN)
    a.add_argument("--out",type=Path,required=True)
    collect(a.parse_args())
