"""Apply the frozen choice and rescue probes to existing LR endpoints and crossing knots."""
import csv
from . import infer, run
from ..role_followup import sources

FIT = "3566493d0fab09575f8cce27a88337021a159c1893c6089bfd75f495c8a1012b"
HASHES = "48f22639611ca9a48246b2e932725979016036c7edf96db5580eb599df8138cb"


def sites(panel):
    a = [s for s in panel["sites"] if s["variant"] in ("lure_old","lure_control")
         and s["lure_class"].startswith("early")]
    z = {v:{(s["family_id"],s["parent_id"],s["position"]) for s in a if s["variant"]==v}
         for v in ("lure_old","lure_control")}
    if len(a)!=2414 or len(z["lure_old"])!=1207 or z["lure_old"]!=z["lure_control"]:
        raise ValueError("Changed early-lure support")
    return a


def plan(q, panel):
    src = q/"results/spectral_lr_control_20261227"
    fit, archive = src/"equal_fit.csv", src/"checkpoint_hashes.json"
    if sources.sha(fit)!=FIT or sources.sha(archive)!=HASHES:
        raise ValueError("Unexpected LR archive")
    checked = run.load(archive)
    entries = {}
    with fit.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            arm = r["arm"]
            steps = {682}
            if r["status"]=="crossed":
                steps.update((int(r["left_step"]), int(r["right_step"])))
            elif r["status"]!="not reached":
                raise ValueError("Unknown equal-fit status")
            for step in sorted(steps,reverse=True):
                ref = checked[arm][str(step)]
                if not ref["evaluated"] or not (q/f"lr/arms/{arm}/step-{step:04d}/model.safetensors").is_file():
                    raise FileNotFoundError(f"{arm} step {step}")
                entries[f"{arm}-s{step}"] = dict(arm=arm,step=step,sha256=ref["sha256"])
    if len(entries)!=24:
        raise ValueError("Missing scheduled LR checkpoints")
    entries = dict(sorted(entries.items(),key=lambda p:p[1]["step"]!=682))
    return entries, FIT, run.DIGEST(sites(panel))


def endpoint(q, desc, device):
    from transformers import AutoTokenizer
    from ..role_followup import lr_eval
    base, receipt = lr_eval.checked_base()
    step = desc["step"]
    folder = q/"lr/arms"/desc["arm"]/f"step-{step:04d}"
    if lr_eval.checkpoint_digest(folder,step)!=desc["sha256"]:
        raise ValueError("LR weight mismatch")
    tok = AutoTokenizer.from_pretrained(base,use_fast=True,local_files_only=True)
    return lr_eval.load_fp32(folder,device), tok, dict(desc,base=receipt)


def score(model,tok,panel,cache,meta,batch,smoke):
    from .mechanism import part
    seq = sites(panel)
    if smoke:
        seq=seq[:4]
    out = []
    for i in range(0,len(seq),384):
        chunk = seq[i:i+384]
        out.extend(part(cache/f"choice-{i:04}.json.gz",meta,[r["id"] for r in chunk],
                        lambda:infer.continuations(model,tok,chunk,batch)))
    return out
