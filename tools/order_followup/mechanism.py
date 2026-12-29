"""Resumable single-GPU experiments using the completed order, mixed and LR archive."""
import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path

from . import mixed, probes, run
from ..role_followup import sources

HERE = Path(__file__).resolve().parent
KINDS = ("mirror", "rescue", "spectral")
LABEL = {0: "seen", "all": "all", "novel": "novel"}


def rescue_rows(panel):
    rows = [dict(r, condition=LABEL[r["k"]]) for r in panel["ladder"] if r["k"] in LABEL]
    ids = [(r["condition"], r["family_id"], r["parent_id"]) for r in rows]
    if (len(set(ids)) != 768 or len(ids) != 768
            or set(Counter(i[1:] for i in ids).values()) != {3}
            or len({i[1] for i in ids}) != 16):
        raise ValueError("Missing matched parents")
    return rows


def mixed_inputs(q):
    path = q / "mixed/mixed"
    plan = run.load(path / "plan.json")
    if mixed.digest({k:v for k,v in plan.items() if k!="panels"}) != mixed.digest(mixed.protocol()):
        raise ValueError("Mixed protocol mismatch")
    jobs = {}
    for j, (b, m, _) in mixed.JOBS.items():
        entry = path / "runs" / j
        stamp = run.load(entry / "trained.json")
        expected = dict(job=j, steps=682, plan=mixed.digest(plan), audit=mixed.digest(plan["panels"][f"{b}-m{m}"]))
        if any(stamp[k] != v for k,v in expected.items()) or not (entry / "weights.pt").is_file():
            raise ValueError("Bad training receipt "+j)
        jobs[j] = dict(sha256=stamp["weights_sha256"], base=stamp["base"])
    return jobs


def manifest(q, kind, batch):
    panel = run.read_panel(q/"order")
    files = ["mechanism"]
    if kind == "mirror":
        from . import mirror
        files.append("mirror")
        jobs = mixed_inputs(q)
        extra = dict(panel=mirror.PANEL, chunk=48)
    else:
        from . import rescue_decode
        files.append("rescue_decode")
        extra = dict(rows=run.DIGEST(rescue_rows(panel)), modes=list(rescue_decode.MODES), chunk=96)
        if kind == "rescue":
            jobs = {g+"-"+a:dict(group=g,arm=a) for g in run.GROUPS for a in sources.ARMS}
        else:
            from . import mechanism_spectral as spec
            files.append("mechanism_spectral")
            jobs, extra["fit_sha256"], extra["lure_sha256"] = spec.plan(q,panel)
    return dict(kind=kind, batch=batch, jobs=jobs, order=run.DIGEST(run.protocol()),
                code={f:probes.sha(HERE/(f+".py")) for f in files}, **extra)


def endpoint(q, kind, key, desc, device):
    import torch
    if kind=="spectral":
        from . import mechanism_spectral as spec
        return spec.endpoint(q, desc, device)
    if kind=="mirror":
        path = q / "mixed/mixed/runs" / key / "weights.pt"
        folder, receipt = sources.stage(mixed.GROUP,"base")
        if desc["base"]!=receipt or desc["sha256"]!=sources.sha(path):
            raise ValueError("Mirror weights or base do not match "+key)
        model, tok = run.load_model(folder, device)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        return model.eval(), tok, desc
    folder, receipt = sources.stage(desc["group"],desc["arm"])
    old = run.load(q/"order/raw"/f"ladder-{key}.json.gz")
    if old["endpoint"] != receipt or old["protocol"] != run.DIGEST(run.protocol()) or old["smoke"]:
        raise ValueError("Wrong E4F endpoint")
    return (*run.load_model(folder, device), receipt)


def check_replay(greedy, replay):
    mismatch = [a["id"] for a,b in zip(greedy,replay,strict=True)
                if any(a[k]!=b[k] for k in ("id","generated_text","stop_reason","answer","valid"))
                or b["n_interventions"]]
    if mismatch:
        raise ValueError(f"No-op replay differed on {len(mismatch)} rows: {mismatch[:5]}")


def part(path, meta, ids, compute):
    if path.is_file():
        obj = run.load(path)
        if obj["meta"] != meta:
            raise ValueError(f"Incompatible part {path}")
        rows = obj["rows"]
    else:
        rows = compute()
    if [r["id"] if "id" in r else r["site"]["id"] for r in rows] != ids:
        raise ValueError("Wrong part IDs")
    if not path.exists():
        run.save(path,dict(meta=meta,rows=rows))
    print(path.parent.name,path.stem,len(rows),flush=True)
    return rows


def evaluate(q, root, plan, key, device, smoke):
    import torch
    import transformers
    kind = plan["kind"]
    model,tok,receipt = endpoint(q,kind,key,plan["jobs"][key],device)
    batch = plan["batch"]
    target = root/("smoke" if smoke else "raw")
    cache = target/"parts"/key
    meta = dict(protocol=run.DIGEST(plan),job=key,endpoint=receipt,smoke=smoke,
                torch=str(torch.__version__),transformers=transformers.__version__)
    output = dict(meta=meta, gpu=torch.cuda.get_device_name(0))
    size = plan["chunk"]
    if kind=="mirror":
        from . import mirror
        panel = mirror.build(probes.load(q/"order/vt"),tok)
        sites = panel["sites"][:4] if smoke else panel["sites"]
        output.update(sha256=panel["sha256"],rows=[])
        for i in range(0,len(sites),size):
            chunk = sites[i:i+size]
            rows = part(cache/f"sites-{i:04}.json.gz",meta,[s["id"] for s in chunk],
                        lambda:mirror.evaluate(model,tok,dict(panel,sites=chunk),batch)["rows"])
            if [r["site"] for r in rows] != chunk:
                raise ValueError("Mirror rows differ from plan")
            output["rows"].extend(rows)
    else:
        from . import rescue_decode as dec
        panel = run.read_panel(q/"order")
        rows = rescue_rows(panel)
        if smoke:
            rows = [r for c in LABEL.values() for r in [r for r in rows if r["condition"]==c][:4]]
        if kind=="spectral":
            from . import mechanism_spectral as spec
            output["choice"] = spec.score(model,tok,panel,cache,meta,batch,smoke)
        output["modes"] = {m:[] for m in plan["modes"]}
        for i in range(0,len(rows),size):
            chunk = rows[i:i+size]
            for mode in plan["modes"]:
                result = part(cache/f"{i:04}-{mode}.json.gz",meta,[r["id"] for r in chunk],
                              lambda:dec.generate(model,tok,chunk,mode,batch))
                for r,inp in zip(result,chunk,strict=True):
                    if r["mode"]!=mode:
                        raise ValueError("Wrong mode")
                    r["condition"]=inp["condition"]
                if mode=="replay":
                    check_replay(output["modes"]["greedy"][i:],result)
                output["modes"][mode].extend(result)
    run.save(target/(key+".json.gz"), output)


def worker(q, root, plan, smoke):
    import fcntl
    import torch
    device = run.setup()
    locks = root/"locks"
    locks.mkdir(exist_ok=True,parents=True)
    for key in plan["jobs"]:
        with (locks/(key+".lock")).open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            out = root/("smoke" if smoke else "raw")/(key+".json.gz")
            if not out.exists():
                print("START",plan["kind"],key,"smoke",smoke,flush=True)
                evaluate(q,root,plan,key,device,smoke)
                gc.collect()
                torch.cuda.empty_cache()
                print("DONE",key,flush=True)
            if smoke:
                break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","worker","smoke","status"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--kind",choices=KINDS,required=True)
    p.add_argument("--batch",type=int,default=32)
    a = p.parse_args()
    if not 1<=a.batch<=64:
        p.error("Invalid batch")
    root, q = a.root.resolve()/a.kind, a.archive.resolve()
    file = root/"manifest.json"
    if a.action=="status":
        plan = run.load(file)
        print(a.kind, "pending", [k for k in plan["jobs"] if not (root/"raw"/(k+".json.gz")).is_file()])
        return
    plan = manifest(q,a.kind,a.batch)
    if file.exists():
        if run.load(file)!=plan:
            raise ValueError("Changed protocol, use a new output root")
    elif a.action=="prepare":
        run.save(file,plan)
    else:
        raise ValueError("Run prepare before worker")
    print(a.kind, run.DIGEST(plan), len(plan["jobs"]), "jobs", flush=True)
    if a.action!="prepare":
        worker(q,root,plan,a.action=="smoke")


if __name__=="__main__":
    main()
