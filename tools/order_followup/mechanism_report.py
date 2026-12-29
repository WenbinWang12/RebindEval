"""Validate and summarize transferred mechanism outputs, without loading a model."""
import argparse
from pathlib import Path

from . import mechanism as m, run, probes, infer, mixed
from ..role_followup import sources


def read_packet(root, plan, name, desc):
    obj = run.load(root/"raw"/(name+".json.gz"))
    meta = obj["meta"]
    if meta["protocol"] != run.DIGEST(plan) or meta["job"]!=name or meta["smoke"]:
        raise ValueError("Stale, smoke or mixed outputs: "+name)
    ep = meta["endpoint"]
    if plan["kind"]=="rescue":
        g,a = desc["group"],desc["arm"]
        spec = sources.source(g,a)
        if (ep["repo"],ep["revision"],ep["subfolder"])!=spec or ep["cell"]["arm"]!=a:
            raise ValueError("Unexpected export "+name)
    elif any(ep[k]!=v for k,v in desc.items()):
        raise ValueError("Unexpected weights "+name)
    return obj


def check_modes(packet, rows, plan):
    groups = packet["modes"]
    if set(groups)!=set(plan["modes"]):
        raise ValueError("Missing mode")
    m.check_replay(groups["greedy"],groups["replay"])
    for mode, records in groups.items():
        for r, ref in zip(records,rows,strict=True):
            if r["mode"]!=mode or r["condition"]!=ref["condition"]:
                raise ValueError("Arm mismatch")
            if r["stop_reason"] not in ("answer_line","eos","token_cap"):
                raise ValueError("Unexpected stop")
            check = infer.generation_record(ref,r["generated_text"],r["stop_reason"]=="eos")
            if any(r[k]!=v for k,v in check.items() if k!="stop_reason"):
                raise ValueError("Rescore mismatch "+r["id"])


def report(root, kind, order, out, fit=None):
    root = root/kind
    plan = run.load(root/"manifest.json")
    if plan["kind"]!=kind or run.DIGEST(run.load(order/"plan.json"))!=plan["order"]:
        raise ValueError("Wrong manifest or input archive")
    for k,h in plan["code"].items():
        if probes.sha(m.HERE/(k+".py"))!=h:
            raise ValueError("Code differs from recorded run: "+k)
    missing = [k for k in plan["jobs"] if not (root/"raw"/(k+".json.gz")).exists()]
    if missing:
        raise ValueError(f"Not reporting incomplete results: {missing}")
    outputs = {}
    if kind!="mirror":
        panel = run.load(order/"order_panel.json.gz")
        if run.DIGEST([panel["sites"],panel["ladder"]])!=run.PANEL:
            raise ValueError("Bad order panel")
        rows = m.rescue_rows(panel)
        if run.DIGEST(rows)!=plan["rows"]:
            raise ValueError("Changed rescue row set")
    for k, desc in plan["jobs"].items():
        packet = read_packet(root,plan,k,desc)
        if kind=="mirror":
            outputs[k] = packet
        else:
            check_modes(packet,rows,plan)
            if kind=="rescue":
                outputs[k] = packet["modes"]
            else:
                outputs[desc["arm"],desc["step"]] = packet
    if kind=="mirror":
        from . import mirror
        if set(outputs)!=set(mixed.JOBS):
            raise ValueError("Incomplete mirror set")
        mirror.report(outputs,out)
    elif kind=="rescue":
        from . import rescue_report
        rescue_report.report(outputs,out)
    else:
        from . import mechanism_spectral as spec, spectral_rescue_report
        sites = spec.sites(panel)
        if (not fit or sources.sha(fit)!=plan["fit_sha256"] or plan["fit_sha256"]!=spec.FIT
                or run.DIGEST(sites)!=plan["lure_sha256"]):
            raise ValueError("Cannot substantiate original training-loss crossing")
        spectral_rescue_report.report(outputs,sites,fit,out)
    print(kind, "verified", len(outputs), "jobs", out)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=m.KINDS,required=True)
    for param in ("root","order","out","fit"):
        p.add_argument("--"+param,type=Path,required=param!="fit")
    report(**vars(p.parse_args()))
