"""Readings of parts A to J on the Muon-pretrained bases. See FOLLOWUP_20270101_L.md. CPU only, NumPy only.

    python -m tools.order_followup.ch_mbase_report --root MBASE --sizes 130m 300m 520m --out DIR

Every part is read by its own frozen report, in a process of its own, and only when its first round is
complete. This module adds two things. It checks that every run took the real rates of its base, and it
writes the family tables of every readout to families_<size>.csv.gz, from which the readings over widths
that ran on different machines can be formed.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import gzip
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import ch_followup as fu, ch_forms_report as fr

SIZES = ("130m", "300m", "520m", "1.2b")
NATIVE = {"adamw": 1e-4, "muon": 1e-3}
AUX = 3e-5
PARTS = "ABCDFGHIJ"
# Parts whose hidden step holds both native optimizers at their native rates. The others hold one.
BOTH = ("A", "B", "D", "H")
REPORTS = {"B": "ch_dataswitch_report", "C": "ch_spectral_report", "D": "ch_swap_report", "F": "ch_rates_report",
           "G": "ch_edit_report", "H": "ch_bridge_report", "I": "ch_edit_adamw_report"}


def folder(base, size, part):
    return base / size / part / (size if part == "J" else "")


def core(path, part):
    """Tasks of the first round that have not ended: done, recorded as failed, or a closed search."""
    plan = json.loads((path / "plan.json").read_text(encoding="utf-8"))
    if part in "GI":
        return [n for n in plan["units"] if not (path / "runs" / n / "done.json").exists()]
    out = []
    for key, e in plan["tasks" if part == "J" else "jobs"].items():
        if part in "CDHJ" and e["block"] != "core":
            continue
        ends = [path / "tasks" / key / "match.json"] if e.get("kind") == "matched" else [
            path / "runs" / key / n for n in ("done.json", "diverged.json")]
        if not any(p.exists() for p in ends):
            out.append(key)
    return out


def real(mbase, kind, label):
    table = {a: b for a, b in mbase["rates"][kind]}
    return label * table[NATIVE[kind]] / NATIVE[kind] if mbase["part"] == "J" else table[label]


def check_applied(mbase, exp, metrics, where):
    """The logged real rates of one run against the plan, at every update."""
    if mbase["part"] in BOTH:
        peaks = {k: real(mbase, k, NATIVE[k]) for k in NATIVE}
    else:
        kind = "adamw" if exp["arm"] == "adamw" else "muon"
        peaks = {kind: real(mbase, kind, exp["lr"])}
    for row in metrics:
        factor = row["aux_lr"] / AUX
        got = row.get("applied", {})
        if set(got) != set(peaks) or any(not math.isclose(got[k], peaks[k] * factor, rel_tol=1e-9) for k in peaks):
            raise ValueError(f"A hidden optimizer did not take the real rate of its base: {where} update {row['step']}")


def finished_runs(path, part, plan):
    """(run, experiment) of every run that is read. A search is read through its accepted run only."""
    if part == "J":
        for name, task in plan["tasks"].items():
            key = name
            if task["kind"] == "matched":
                record = path / "tasks" / name / "match.json"
                match = json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}
                if match.get("accepted") is None:
                    continue
                key = match["key"]
            done = path / "runs" / key / "done.json"
            if done.exists():
                yield key, json.loads(done.read_text(encoding="utf-8"))["meta"]["experiment"]
        return
    for key, exp in plan["jobs"].items():
        if (path / "runs" / key / "done.json").exists():
            yield key, exp


def read_run(job):
    """Rows of every readout of one run, after the check of its rates. Runs in a process of its own."""
    size, part, key, exp, mbase, where = job
    rows, signature = [], None
    for f in sorted(Path(where).glob("*.json.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as h:
            packet = json.load(h)
        if "transfer" not in packet or "grid" not in packet or "by_family" not in packet["grid"]:
            continue
        if exp is not None and packet["step"] == 682:
            check_applied(mbase, exp, packet["metrics"], f"{size} {part} {key} {packet['label']}")
        table, signature = fr.family_table(packet, signature)
        norm = packet.get("displacement", {}).get("norm", "")
        head = [part, key, packet["label"], packet.get("step", ""), f"{packet['monitor']:.6g}",
                f"{norm:.6g}" if norm != "" else ""]
        for fid, row in zip(sorted(packet["grid"]["by_family"]), np.asarray(table), strict=True):
            rows.append([*head, fid, *[f"{x:.6g}" for x in row]])
    if not rows:
        raise ValueError(f"A finished run has no readout: {size} {part} {key}")
    return rows, fu.digest(signature)


def tables(base, size, out, pool):
    """Family tables of every readout of a width, with the check of its rates. Returns the number of runs by part."""
    counts, todo = {}, []
    for part in PARTS:
        path = folder(base, size, part)
        if not (path / "plan.json").exists():
            continue
        plan = json.loads((path / "plan.json").read_text(encoding="utf-8"))
        mbase = plan["mbase"]
        if (mbase["size"], mbase["part"], mbase["scale"]["group"]) != (size, part, size + "-muon"):
            raise ValueError(f"The root of {size} {part} belongs to another width, part or base")
        runs = ([(n, None) for n in plan["units"] if (path / "runs" / n / "done.json").exists()] if part in "GI"
                else list(finished_runs(path, part, plan)))
        counts[part] = len(runs)
        todo += [(size, part, key, exp, mbase, str(path / "runs" / key)) for key, exp in runs]
    buffer, texts = io.StringIO(), {}
    w = csv.writer(buffer, lineterminator="\n")
    w.writerow(["part", "run", "label", "step", "train_M", "displacement", "family", *fr.ALL])
    for job, (rows, signature) in zip(todo, pool.map(read_run, todo), strict=True):
        if texts.setdefault(job[1], signature) != signature:
            raise ValueError(f"Runs of one part were scored on different texts: {size} {job[1]} {job[2]}")
        w.writerows(rows)
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"families_{size}.csv.gz").open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as h:
        h.write(buffer.getvalue().encode())
    return counts


def report(job):
    """Run one frozen report and keep what it prints."""
    module, args, out = job
    out.mkdir(parents=True, exist_ok=True)
    got = subprocess.run([sys.executable, "-m", "tools.order_followup." + module, *map(str, args), "--out", str(out)],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    (out / "stdout.txt").write_text(got.stdout, encoding="utf-8")
    return got.returncode, got.stdout


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--sizes", nargs="+", choices=SIZES, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--processes", type=int, default=min(16, max(1, (os.cpu_count() or 2) // 4)))
    args = p.parse_args()
    ready, missing, failed, counts, todo = {}, {}, [], {}, []
    for size in args.sizes:
        for part in PARTS:
            path = folder(args.root, size, part)
            left = core(path, part)
            if left:
                missing[f"{size} {part}"] = left
            else:
                ready.setdefault(part, {})[size] = path
    with ProcessPoolExecutor(args.processes) as pool:
        for size in args.sizes:
            counts[size] = tables(args.root, size, args.out, pool)
            print(size, "real rates as registered in every run read:", counts[size], flush=True)
    if "A" in ready:
        # No width here is the one on which the predictions were formed, so none carries the plain name 300m.
        scales = [x for s, path in ready["A"].items() for x in ("--scale", f"{s}-muon={path}")]
        todo.append(("ch_scales_report", scales, args.out / "A"))
        todo.append(("ch_forms_report", ["scales", *scales], args.out / "E_A"))
    if "J" in ready:
        todo.append(("ch_equal_report", [x for s, path in ready["J"].items() for x in ("--root", f"{s}={path}")], args.out / "J"))
    for part, module in REPORTS.items():
        for size, path in ready.get(part, {}).items():
            options = ["--root", path]
            if part == "D" and size in ready.get("C", {}):
                options += ["--rerun", ready["C"][size]]
            todo.append((module, options, args.out / size / part))
            if part in "BC":
                todo.append(("ch_forms_report", ["dataswitch" if part == "B" else "spectral", "--root", path],
                             args.out / size / ("E_" + part)))
    with ThreadPoolExecutor(args.processes) as pool:
        for (module, _, out), (code, text) in zip(todo, pool.map(report, todo), strict=True):
            name = out.relative_to(args.out).as_posix()
            print(f"== {name} {module} exit {code}\n{text}", flush=True)
            if code:
                failed.append(name)
    for size in args.sizes:
        for part in PARTS:
            plan = args.out / size / part / "plan.json"
            plan.parent.mkdir(parents=True, exist_ok=True)
            plan.write_bytes((folder(args.root, size, part) / "plan.json").read_bytes())
    fu.save_json(args.out / "summary.json", dict(sizes=args.sizes, runs_read=counts, first_round_missing=missing, reports_failed=failed))
    print("first round missing:", {k: len(v) for k, v in missing.items()} or "nothing")
    print("REPORTS FAILED: " + " ".join(failed) if failed else "ALL REPORTS OF COMPLETE PARTS WRITTEN")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
