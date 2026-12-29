"""Paired effects of free-running LHS edits on ALL and NOVEL relative to Seen.

All rates use the full set of 256 parents, including unchanged and untriggered
outputs. Replay is a protocol check. Never interpret changes if it fails.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import rescue_decode, run, stats
from ..role_followup import sources

GROUPS = run.GROUPS
MODES = rescue_decode.MODES
ARMS = ("none", "all")
CONDITIONS = ("seen", "all", "novel")
RATES = ("valid", "answer", "trigger", "unknown_trigger", "early_trigger", "intervened")
OUTCOMES = ("valid", "answer")
CONTRASTS = ([(m, None) for m in MODES] + [(m, "greedy") for m in MODES if m != "greedy"]
             + [("ready", "sham")])


def index(records, mode):
    table = {c:{} for c in CONDITIONS}
    for r in records:
        c, key = r["condition"], (r["family_id"], r["parent_id"])
        if c not in table or key in table[c] or r.get("mode",mode) != mode:
            raise ValueError(f"Bad or duplicate {mode} key {c}, {key}")
        if any(r[k] not in (True, False) for k in OUTCOMES):
            raise ValueError("Invalid outcome flag")
        table[c][key] = r
    sizes = Counter(f for f,_ in table["seen"])
    if len(sizes) != 16 or set(sizes.values()) != {16}:
        raise ValueError("Expected 16 families with 16 parents each")
    for c in CONDITIONS:
        if table[c].keys() != table["seen"].keys():
            raise ValueError("Condition parent support mismatch")
        if len({r["id"] for r in table[c].values()}) != len(table[c]):
            raise ValueError(f"Repeated record ID in {mode}/{c}")
    return table


def observations(r):
    u, e, edits = (r[k] for k in ("n_unknown", "n_early", "n_interventions"))
    if min(u,e,edits) < 0 or edits > u+e:
        raise ValueError(f"Bad intervention counts: {r['id']}")
    if "events" in r:
        events = r["events"]
        if (len(events) != u+e or sum(x["status"] == "unknown" for x in events) != u
                or sum(x["status"] == "early" for x in events) != e
                or sum(x["original"] != x["chosen"] for x in events) != edits):
            raise ValueError(f"Trace/count mismatch: {r['id']}")
    return r["valid"], r["answer"], u+e > 0, u > 0, e > 0, edits > 0


def collect(outputs):
    expected = {f"{g}-{a}" for g in GROUPS for a in ARMS}
    if outputs.keys() != expected:
        raise ValueError(f"Unexpected or missing endpoints: {sorted(expected ^ outputs.keys())}")
    # All modes, optimizers and bases share this exact ordering by family and parent.
    x = np.empty((len(GROUPS), 2, len(MODES), len(CONDITIONS), 256, len(RATES)), dtype=np.int8)
    audit, reference = [], None
    for gi,g in enumerate(GROUPS):
        for ai,a in enumerate(ARMS):
            modes = outputs[f"{g}-{a}"]
            if modes.keys() != set(MODES):
                raise ValueError(f"Incomplete or unknown modes for {g}-{a}")
            items = {m:index(modes[m],m) for m in MODES}
            if reference is None:
                reference = items["greedy"]
            for ci,c in enumerate(CONDITIONS):
                keys = sorted(reference[c])
                for mi,m in enumerate(MODES):
                    rows = items[m][c]
                    if rows.keys() != reference[c].keys():
                        raise ValueError(f"Unpaired parents for {g}-{a}/{m}/{c}")
                    flags = Counter()
                    for pi,k in enumerate(keys):
                        r, native = rows[k], items["greedy"][c][k]
                        x[gi,ai,mi,ci,pi] = observations(r)
                        bad_id = r["id"] != reference[c][k]["id"] or r["id"] != native["id"]
                        text = r["generated_text"] != native["generated_text"]
                        stop = r["stop_reason"] != native["stop_reason"]
                        score = any(r[s] != native[s] for s in OUTCOMES)
                        trigger = any(r[t] != native[t] for t in ("n_early","n_unknown"))
                        edit = r["n_interventions"] > 0
                        mismatch = bad_id or (m in ("greedy","replay") and (text or stop or score or edit))
                        flags.update(dict(id_mismatch=bad_id, text_change=text, stop_change=stop,
                                          score_change=score, trigger_change=trigger,
                                          no_edit_change=not edit and (text or stop or score),
                                          n_early=r["n_early"], n_unknown=r["n_unknown"],
                                          n_interventions=r["n_interventions"], mismatch=mismatch))
                    audit.append(dict(group=g,arm=sources.ARMS[a],mode=m,condition=c,n=len(keys),**flags))
    return x, audit


def counts(x):
    """Pooled counts are exact sums across fixed bases. Help and harm use paired binary flips."""
    for group, arr in [*zip(GROUPS, x), ("macro", np.concatenate(list(x),axis=3))]:
        for ai, a in enumerate(ARMS):
            for mi,m in enumerate(MODES):
                for ci,c in enumerate(CONDITIONS):
                    z = arr[ai,mi,ci]
                    info = dict(group=group, arm=sources.ARMS[a], mode=m, condition=c, n=len(z))
                    info.update({name:int(values.sum()) for name,values in zip(RATES,z.T)})
                    for ref in ("greedy","sham"):
                        diff = z-arr[ai,MODES.index(ref),ci]
                        for name, values in zip(OUTCOMES,diff.T):
                            info[f"{name}_help_vs_{ref}"] = int((values > 0).sum())
                            info[f"{name}_harm_vs_{ref}"] = int((values < 0).sum())
                    yield info


def effects(x):
    """Pair before collapsing. Each family contributes one mean of 16 parents to each contrast."""
    means = 100*x.reshape(*x.shape[:4],16,16,len(RATES)).mean(axis=5)
    weights = stats.weights(16)
    labels = (*CONDITIONS, "all_minus_seen", "novel_minus_seen")
    for group, arr in [*zip(GROUPS, means), ("macro", means.mean(axis=0))]:
        for m, ref in CONTRASTS:
            cell = arr[:,MODES.index(m)]
            if ref:
                cell = cell-arr[:,MODES.index(ref)]
            # Final tensor indexes optimizer/paired gap, condition/Seen difference, family, metric.
            z = np.concatenate([cell, cell[:,1:]-cell[:,:1]], axis=1)
            z = np.concatenate([z, z[1:]-z[:1]], axis=0)
            # Trigger diagnostics are rates by condition. D and intervention changes are outcomes.
            for ci,c in enumerate(labels):
                fields = RATES if not ref and c in CONDITIONS else OUTCOMES
                values = z[:,ci,:,:len(fields)]
                draws = np.einsum("df,afm->dam",weights,values)
                lo, hi = np.quantile(draws,[.025,.975],axis=0)
                point = values.mean(axis=1)
                for j, metric in enumerate(fields):
                    row = dict(group=group, bases=len(GROUPS) if group=="macro" else 1, mode=m,
                               reference=ref or "level", condition=c, metric=metric)
                    for i, key in enumerate(("adamw","muon","gap")):
                        prefix = "" if key == "gap" else key+"_"
                        row.update({key:float(point[i,j]), prefix+"lo":float(lo[i,j]), prefix+"hi":float(hi[i,j])})
                    yield row


def report(outputs, out):
    """Validate complete endpoint outputs and save paired rates, D and changes in D."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)

    def save(summary):
        tmp = out/"summary.json.part"
        tmp.write_text(json.dumps(summary,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        tmp.replace(out/"summary.json")

    summary = dict(status="incomplete", draws=stats.DRAWS, seed=stats.SEED, paired_bases=len(GROUPS),
                   families=16, parents=256,
                   definition="gap = Muon - AdamW. D = gap(condition) - gap(seen) in *_minus_seen rows. "
                              "reference=level reports the mode itself, otherwise mode minus reference. "
                              "Rates are percentages of all outputs. Contrasts are percentage points. "
                              "Intervals resample families jointly across fixed bases, arms and conditions.",
                   trigger="Any unknown or early LHS proposal. Intervened means at least one replacement.")
    try:
        x, audit = collect(outputs)
    except (KeyError, ValueError, TypeError) as exc:
        save(dict(summary,error=str(exc)))
        raise
    stats.save_csv(out/"replay_audit.csv", audit)
    replay = [r for r in audit if r["mode"] == "replay"]
    summary.update(replay_rows=sum(r["n"] for r in replay),
                   replay_mismatches=sum(r["mismatch"] for r in replay),
                   replay_trigger_disagreements=sum(r["trigger_change"] for r in replay),
                   protocol_mismatches=sum(r["mismatch"] for r in audit),
                   unedited_changes=sum(r["no_edit_change"] for r in audit))
    if summary["protocol_mismatches"]:
        save(dict(summary,status="failed_audit"))
        raise ValueError("Greedy/replay or ID mismatch. See replay_audit.csv")
    pairs = list(effects(x))
    totals = list(counts(x))
    stats.save_csv(out/"effects.csv",pairs)
    stats.save_csv(out/"counts.csv",totals)
    summary.update(status="complete", macro=[r for r in pairs if r["group"]=="macro"],
                   macro_counts=[r for r in totals if r["group"]=="macro"])
    save(summary)
    return summary
