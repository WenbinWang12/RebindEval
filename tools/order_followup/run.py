"""Frozen endpoint tasks for next-name likelihoods, displacement counts, and rank cuts."""
import argparse
import gc
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from . import infer, panels, probes, truncate
from ..role_followup import sources
from ..role_followup.run import load_model
from ..role_followup.report import load

HERE = Path(__file__).resolve().parent
DIGEST = probes.vt_task.digest
PANEL = "bed0f82761a8046b2bf9cc903838315c359eda284b711b911bfce683a40c2083"
TOKENIZER = "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b"
GROUPS = sorted(sources.GROUPS, key=lambda g: (["300m","520m","130m","1.2b"].index(sources.GROUPS[g]["size"]),g))


def save(dest, data):
    dest.parent.mkdir(parents=True, exist_ok=True)
    b = json.dumps(data, allow_nan=False, ensure_ascii=False, sort_keys=True).encode()
    tmp = dest.with_name(dest.name+f".{os.getpid()}.part")
    tmp.write_bytes(gzip.compress(b, compresslevel=5, mtime=0) if dest.suffix==".gz" else b)
    tmp.replace(dest)


def protocol():
    files = [HERE/(n+".py") for n in ("run","panels","infer","order","probes","truncate")]
    files += [probes.VT/"vt_task.py", probes.VT/"vt_generate.py", sources.HERE/"sources.py",
              sources.HERE/"run.py", sources.BASES, HERE.parent/"role_gradient_decomp_20261225.py"]
    return dict(code={p.relative_to(HERE.parent).as_posix(): probes.sha(p) for p in files},
                hashes=probes.FILES, panel=PANEL, revisions=sources.REVISIONS, tokenizer=TOKENIZER,
                generation="greedy256", precision="fp32_eager", arm_map=sources.ARMS)


def jobs():
    return [(kind, g, arm) for kind in ("ladder","choice","rank") for g in GROUPS
            if kind != "rank" or sources.GROUPS[g]["size"] in ("300m","520m")
            for arm in sources.ARMS]


def prepare(root):
    from tokenizers import Tokenizer
    root.mkdir(exist_ok=True, parents=True)
    data = root/"vt"
    if not data.exists():
        subprocess.run([sys.executable, str(probes.VT/"vt_generate.py"), "--out", str(data)], check=True)
    v1 = probes.load(data)
    plan = protocol()
    if (root/"plan.json").exists():
        if load(root/"plan.json") != plan:
            raise ValueError("Incompatible run. Use a fresh output directory.")
        read_panel(root)
        return
    path = sources.download("300m-adamw", "none", "tokenizer.json")
    if sources.sha(path) != TOKENIZER:
        raise ValueError("Unexpected tokenizer")
    panel = panels.make(v1, Tokenizer.from_file(str(path)))
    if panel["sha256"] != PANEL:
        raise ValueError("Changed panel "+panel["sha256"])
    save(root/"order_panel.json.gz", panel)
    save(root/"flow.json", panel["flow"])
    save(root/"plan.json", plan)
    print("Prepared", len(jobs()), "jobs", panel["flow"], flush=True)


def read_panel(root):
    if load(root/"plan.json") != protocol():
        raise ValueError("Run protocol mismatch")
    x = load(root/"order_panel.json.gz")
    if DIGEST([x["sites"], x["ladder"]]) != PANEL or x["sha256"] != PANEL:
        raise ValueError("Corrupt order panel")
    return x


def key(job):
    return "-".join(job)


def setup():
    import torch
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose one allocated GPU per worker via CUDA_VISIBLE_DEVICES")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda:0")


def evaluate(root, job, panel, batch, device, smoke=False):
    import torch
    import transformers
    kind, group, arm = job
    folder, receipt = sources.stage(group, arm)
    model, tok = load_model(folder, device)
    target = root/("smoke" if smoke else "raw")/(key(job)+".json.gz")
    common = dict(group=group, arm=arm, kind=kind, protocol=DIGEST(protocol()), endpoint=receipt,
                  batch=batch, torch=str(torch.__version__), transformers=transformers.__version__,
                  gpu=torch.cuda.get_device_name(0), smoke=smoke)
    if kind=="choice":
        sites = panel["sites"]
        if smoke:
            sites = [next(s for s in sites if s["variant"]==v)
                     for v in sorted({s["variant"] for s in sites})]
        parts = []
        for offset in range(0, len(sites), 384):
            chunk = sites[offset:offset+384]
            part = target.parent/"chunks"/key(job)/f"{offset:05}.json.gz"
            if part.exists():
                data = load(part)
                if data["protocol"] != common["protocol"] or data["endpoint"] != receipt:
                    raise ValueError("Incompatible checkpoint")
            else:
                data = dict(**common, rows=infer.continuations(model, tok, chunk, batch))
                save(part, data)
            if [r["id"] for r in data["rows"]] != [s["id"] for s in chunk]:
                raise ValueError("Wrong chunk")
            parts.extend(data["rows"])
            print(key(job),len(parts),"/",len(sites),flush=True)
        save(target,dict(**common,rows=parts))
    elif kind=="ladder":
        rows = panel["ladder"]
        if smoke:
            rows = rows[:8]
        save(target,dict(**common,rows=infer.generate(model,tok,rows,batch)))
    elif kind=="rank":
        base_dir, base_receipt = sources.stage(group,"base")
        v1 = probes.load(root/"vt")
        records = {}
        def readout(label, info):
            records[label] = dict(norms=info)
            for k in ("M","G1","G2"):
                rows=v1[k][:2] if smoke else v1[k]
                records[label][k] = infer.generate(model,tok,rows,batch)
            print(key(job),label,flush=True)
        readout("full",{})
        truncate.evaluate(model,base_dir,readout)
        save(target,dict(**common,base=base_receipt,variants=records))
    else:
        raise ValueError(kind)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def worker(root, batch, smoke=False, kinds=None, groups=None):
    import fcntl
    device, panel = setup(), read_panel(root)
    locks = root/"locks"
    locks.mkdir(exist_ok=True)
    failed = []
    # A smoke run uses the same pipelines but never fulfils a full-run task.
    for job in jobs():
        kind,group,arm = job
        if smoke and (group, arm) != ("300m-adamw","none"):
            continue
        if kinds and kind not in kinds or groups and group not in groups:
            continue
        name = key(job)
        out = root/("smoke" if smoke else "raw")/(name+".json.gz")
        with (locks/(name+".lock")).open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if out.exists():
                continue
            print("START",name,flush=True)
            try:
                evaluate(root,job,panel,batch,device,smoke)
                print("DONE",name,flush=True)
            except Exception:
                traceback.print_exc()
                failed.append(name)
                if smoke:
                    raise
    if failed:
        raise RuntimeError(f"Failed jobs, retry after resolving the errors: {failed}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","smoke","worker","status","report"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--kinds",nargs="+",choices=("choice","ladder","rank"))
    p.add_argument("--groups",nargs="+",choices=GROUPS)
    args=p.parse_args()
    root=args.root.resolve()
    if not 1 <= args.batch <= 64:
        p.error("batch must be between 1 and 64")
    if args.action=="prepare":
        prepare(root)
    elif args.action=="status":
        missing=[key(j) for j in jobs() if not (root/"raw"/(key(j)+".json.gz")).exists()]
        print(json.dumps(dict(total=len(jobs()), remaining=missing),indent=2))
    elif args.action=="report":
        from . import summarize
        summarize.report(root)
    else:
        worker(root,args.batch,args.action=="smoke",args.kinds,args.groups)


if __name__=="__main__":
    main()
