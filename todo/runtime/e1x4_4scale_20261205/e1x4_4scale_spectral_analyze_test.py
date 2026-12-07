"""Synthetic test of e1x4_4scale_spectral_analyze.py (2026-12-07). No spectral 4x result existed when this was
written: the "spectral" cells here are the registered 300M AdamW/Muon cells under other names, so every expected
value is known in advance. Inputs are the curve files of the AdamW/Muon reading of 12-06 in this repository.

usage: python -I e1x4_4scale_spectral_analyze_test.py <repo root> <work dir>     (the work dir is emptied first)
  p05 := the Muon cells (both sources)     -> p05 - Muon must be exactly 0 with interval [0, 0]
  p1  := the AdamW cells, source M only    -> p1 - Muon estimate must equal -(registered Muon - AdamW at 4x, M)
  A/p1 unresolved                          -> no cell, reading "not evaluable"
"""
import csv
import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

repo, work = Path(sys.argv[1]), Path(sys.argv[2])
if work.exists():
    shutil.rmtree(work)
work.mkdir(parents=True)
cur = work / "curves"
cur.mkdir()
for gz in sorted((repo / "analysis/e1x4_4scale_reading_20261206/curves").glob("*_curves_long.csv.gz")):
    (cur / gz.name[:-3]).write_bytes(gzip.decompress(gz.read_bytes()))
reader = repo / "todo/runtime/e1x4_4scale_20261205/e1x4_4scale_spectral_analyze.py"
base = repo / "todo/runtime/e1x4_4scale_20261205/e1x4_4scale_analyze.py"
registered = repo / "analysis/e1x4_4scale_reading_20261206/E1X4_4SCALE_RESULTS.json"
reg = json.loads(registered.read_text(encoding="utf-8"))
checks = []


def check(name, ok, detail=""):
    checks.append(ok)
    print(("PASS " if ok else "FAIL ") + name + (" | " + str(detail) if detail and not ok else ""))


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write(path, rs):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)


def fake(src_rows, mapping):
    """mapping: {(optimizer, source): arm}; returns relabelled rows and the cell list."""
    out, cells = [], {}
    for r in src_rows:
        arm = mapping.get((r["optimizer"], r["source"]))
        if arm is None:
            continue
        cid = f"fake-{r['source']}-{arm}-k{r['rotation']}"
        cells[cid] = {"id": cid, "arm": arm, "source": r["source"], "rotation": int(r["rotation"]), "optimizer": "spectral",
                      "steps": 2728, "order_seed": int(r["seed"])}
        out.append({**r, "cell": cid, "optimizer": "spectral"})
    return out, cells


def run(tag, x4s, camp, extra=()):
    out = work / tag
    cmd = [sys.executable, "-X", "utf8", "-I", str(reader), "--scale", "300m", "--base", str(base),
           "--x4", str(cur / "300m_e1x4_curves_long.csv"), "--x2", str(cur / "300m_e1long_curves_long.csv"),
           "--x1", str(cur / "300m_x1_selected_curves_long.csv"), "--registered", str(registered),
           "--x4-spectral", str(x4s), "--spectral-campaign", str(camp), "--out", str(out), *map(str, extra)]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    res = json.loads((out / "E1X4_4SCALE_SPECTRAL_RESULTS.json").read_text(encoding="utf-8")) if p.returncode == 0 else None
    return p, res


x4 = rows(cur / "300m_e1x4_curves_long.csv")
x1 = rows(cur / "300m_x1_selected_curves_long.csv")
MAP = {("muon", "A"): "spectral_p05", ("muon", "M"): "spectral_p05", ("adamw", "M"): "spectral_p1"}
srows, cells = fake(x4, MAP)
camp = {"size": "300m", "phase": "E1", "budget": "e1x4", "cells": list(cells.values()),
        "unresolved": [{"unit": "A/spectral_p1", "status": "unresolved", "tested": []}]}
write(work / "x4s.csv", srows)
(work / "camp.json").write_text(json.dumps(camp), encoding="utf-8")

# 1. happy path, 4x only
p, res = run("happy", work / "x4s.csv", work / "camp.json")
check("happy: exit 0", p.returncode == 0, p.stderr[-400:])
if res:
    pr = res["primary"]
    for src in "AM":
        d = pr[f"300m/{src}/p05-muon"]["x4"]
        check(f"p05 := Muon, source {src}: estimate 0 and interval [0, 0], 32 units", d["estimate"] == 0 and d["ci95"] == [0, 0] and d["n_units"] == 32, d)
    d = pr["300m/M/p1-muon"]["x4"]
    want = -reg["primary"]["300m/M/muon-adamw"]["x4"]["estimate"]
    check("p1 := AdamW, source M: estimate = -(registered Muon - AdamW)", abs(d["estimate"] - want) < 1e-9, (d["estimate"], want))
    check("A/p1: state unresolved, no value", pr["300m/A/p1-muon"] == {"x4": None, "state": "unresolved", "x1": None, "x1_state": "unresolved"}, pr["300m/A/p1-muon"])
    check("reading: not evaluable, names source A as unresolved", pr["300m/spectral_reading"].startswith("not evaluable") and "source A: unresolved" in pr["300m/spectral_reading"], pr["300m/spectral_reading"])
    check("arms analysed at 4x", res["arms_analysed"]["x4"] == ["A/spectral_p05", "M/spectral_p05", "M/spectral_p1"], res["arms_analysed"])
    check("no arm pending at 4x; all four pending/unresolved at 1x handled", res["arms_pending"]["x4"] == [] and res["arms_pending"]["x1"] == ["A/spectral_p05", "M/spectral_p05", "M/spectral_p1"], res["arms_pending"])
    check("levels of p05 equal the registered Muon levels at 4x",
          all(res["levels"][f"300m/{s}/{pb}/L0/spectral_p05"][1:] == reg["levels"][f"300m/{s}/{pb}/L0/muon"][2:] for s in "AM" for pb in ("M", "G1", "G2")))
    check("levels of adamw/muon equal the registered ones",
          all(res["levels"][f"300m/{s}/{pb}/L0/{a}"] == reg["levels"][f"300m/{s}/{pb}/L0/{a}"][:1] + reg["levels"][f"300m/{s}/{pb}/L0/{a}"][2:]
              for s in "AM" for pb in ("M", "G1", "G2") for a in ("adamw", "muon")))
    check("stability of p05 equals the registered Muon stability", all(res["stability"][f"300m/{s}/spectral_p05"] == reg["stability"][f"300m/{s}/muon"] for s in "AM"))
    check("AUC of p05 equals the registered Muon AUC", all(res["auc"][f"300m/{s}/spectral_p05"] == reg["auc"][f"300m/{s}/muon"] for s in "AM"))
    check("label carries 'still moving' exactly when an arm is unstable",
          all(("still moving" in pr[f"300m/{s}/p05-muon"]["label"]) == (not reg["stability"][f"300m/{s}/muon"]["stable"]) for s in "AM"))

# 2. second run into the same directory is refused
p2, _ = run("happy", work / "x4s.csv", work / "camp.json")
check("existing output is not overwritten", p2.returncode != 0 and "refusing to overwrite" in p2.stderr)

# 3. both sources have p1 -> the three-way reading is used
srows3, cells3 = fake(x4, {**MAP, ("adamw", "A"): "spectral_p1"})
write(work / "x4s3.csv", srows3)
(work / "camp3.json").write_text(json.dumps({**camp, "cells": list(cells3.values()), "unresolved": []}), encoding="utf-8")
p, res = run("both", work / "x4s3.csv", work / "camp3.json")
check("both sources: exit 0", p.returncode == 0, p.stderr[-400:])
if res:
    cis = [res["primary"][f"300m/{s}/p1-muon"]["x4"]["ci95"] for s in "AM"]
    want = "advantage persists" if all(c[0] > 0 for c in cis) else "does not persist" if all(c[0] <= 0 <= c[1] for c in cis) else "partial"
    check("both sources: reading is one of the three and matches its intervals", res["primary"]["300m/spectral_reading"] == want, (res["primary"]["300m/spectral_reading"], cis))

# 4. a cell that has not reached 2728 -> its arm is pending for that source, the other source is still read
srows4 = [r for r in srows if not (r["cell"] == "fake-M-spectral_p1-k2" and r["step"] == "2728")]
write(work / "x4s4.csv", srows4)
p, res = run("pending", work / "x4s4.csv", work / "camp.json")
check("pending cell: exit 0", p.returncode == 0, p.stderr[-400:])
if res:
    check("pending cell: M/p1 pending, not read", res["arms_pending"]["x4"] == ["M/spectral_p1"] and res["primary"]["300m/M/p1-muon"]["x4"] is None and res["primary"]["300m/M/p1-muon"]["state"] == "pending", res["arms_pending"])
    check("pending cell: reading names both sources", "source A: unresolved" in res["primary"]["300m/spectral_reading"] and "source M: pending" in res["primary"]["300m/spectral_reading"], res["primary"]["300m/spectral_reading"])
    check("pending cell: p05 values unchanged by it (same generator position)",
          all(res["primary"][f"300m/{s}/p05-muon"]["x4"]["estimate"] == 0 for s in "AM"))

# 5. a whole rotation missing -> pending
srows5 = [r for r in srows if r["cell"] != "fake-A-spectral_p05-k2"]
write(work / "x4s5.csv", srows5)
p, res = run("norot", work / "x4s5.csv", work / "camp.json")
check("missing rotation: A/p05 pending", p.returncode == 0 and res["arms_pending"]["x4"] == ["A/spectral_p05"], p.stderr[-300:])

# 6. refusals
write(work / "x4s6.csv", srows + [{**srows[0], "cell": "not-registered"}])
p, _ = run("unreg", work / "x4s6.csv", work / "camp.json")
check("a cell the campaign does not register is refused", p.returncode != 0 and "does not register" in p.stderr, p.stderr[-300:])
bad = dict(camp, cells=[dict(c, source="A") if c["id"] == "fake-M-spectral_p1-k0" else c for c in camp["cells"]])
(work / "camp7.json").write_text(json.dumps(bad), encoding="utf-8")
p, _ = run("mismatch", work / "x4s.csv", work / "camp7.json")
check("a cell whose source differs from its registration is refused", p.returncode != 0 and "does not match its registration" in p.stderr, p.stderr[-300:])
(work / "camp8.json").write_text(json.dumps(dict(camp, size="520m")), encoding="utf-8")
p, _ = run("size", work / "x4s.csv", work / "camp8.json")
check("a campaign of another size is refused", p.returncode != 0 and "not a main 4x spectral campaign" in p.stderr, p.stderr[-300:])
(work / "camp9.json").write_text(json.dumps(dict(camp, phase="SMOKE")), encoding="utf-8")
p, _ = run("smoke", work / "x4s.csv", work / "camp9.json")
check("a smoke campaign is refused", p.returncode != 0 and "not a main 4x spectral campaign" in p.stderr, p.stderr[-300:])
dup = dict(camp, cells=camp["cells"] + [dict(cells["fake-M-spectral_p1-k0"], id="dup")])
(work / "camp10.json").write_text(json.dumps(dup), encoding="utf-8")
write(work / "x4s10.csv", srows + [{**r, "cell": "dup"} for r in srows if r["cell"] == "fake-M-spectral_p1-k0"])
p, _ = run("dup", work / "x4s10.csv", work / "camp10.json")
check("two cells for one (arm, source, rotation) are refused", p.returncode != 0 and "two cells for" in p.stderr, p.stderr[-300:])
(work / "camp11.json").write_text(json.dumps(dict(camp, unresolved=[{"unit": "M/spectral_p1"}])), encoding="utf-8")
p, _ = run("unres", work / "x4s.csv", work / "camp11.json")
check("an arm listed as unresolved that has a cell is refused", p.returncode != 0 and "listed as unresolved and has a 4x cell" in p.stderr, p.stderr[-300:])
tampered = work / "base_tampered.py"
tampered.write_text(base.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
out = work / "tamper"
p = subprocess.run([sys.executable, "-X", "utf8", "-I", str(reader), "--scale", "300m", "--base", str(tampered),
                    "--x4", str(cur / "300m_e1x4_curves_long.csv"), "--x2", str(cur / "300m_e1long_curves_long.csv"),
                    "--x1", str(cur / "300m_x1_selected_curves_long.csv"), "--registered", str(registered),
                    "--x4-spectral", str(work / "x4s.csv"), "--spectral-campaign", str(work / "camp.json"), "--out", str(out)],
                   capture_output=True, text=True, encoding="utf-8")
check("a changed base reader is refused", p.returncode != 0 and "not the registered AdamW/Muon reader" in p.stderr, p.stderr[-300:])
regbad = json.loads(registered.read_text(encoding="utf-8"))
regbad["primary"]["300m/M/muon-adamw"]["x4"]["ci95"][0] += 1e-9
(work / "reg_bad.json").write_text(json.dumps(regbad), encoding="utf-8")
p = subprocess.run([sys.executable, "-X", "utf8", "-I", str(reader), "--scale", "300m", "--base", str(base),
                    "--x4", str(cur / "300m_e1x4_curves_long.csv"), "--x2", str(cur / "300m_e1long_curves_long.csv"),
                    "--x1", str(cur / "300m_x1_selected_curves_long.csv"), "--registered", str(work / "reg_bad.json"),
                    "--x4-spectral", str(work / "x4s.csv"), "--spectral-campaign", str(work / "camp.json"), "--out", str(work / "regbad")],
                   capture_output=True, text=True, encoding="utf-8")
check("a registered reading that is not reproduced exactly stops the run", p.returncode != 0 and "is not the registered value" in p.stderr, p.stderr[-300:])
p = subprocess.run([sys.executable, "-X", "utf8", "-I", str(reader), "--scale", "520m", "--base", str(base),
                    "--x4", str(cur / "520m_e1x4_curves_long.csv"), "--x2", str(cur / "520m_e1long_curves_long.csv"),
                    "--x1", str(cur / "520m_x1_selected_curves_long.csv"), "--registered", str(registered),
                    "--x4-spectral", str(work / "x4s.csv"), "--spectral-campaign", str(work / "camp.json"), "--out", str(work / "s520")],
                   capture_output=True, text=True, encoding="utf-8")
check("520M: the registered reading is reproduced, then the 300M campaign is refused", p.returncode != 0 and "not a main 4x spectral campaign" in p.stderr, p.stderr[-300:])

# 7. 1x: p05 := the 1x Muon cells, p1 := the 1x AdamW cells of source M; plus an unlisted cell in the file
s1rows, c1 = fake(x1, MAP)
extra = [{**r, "cell": "another-grid-rate", "optimizer": "spectral"} for r in x1 if r["optimizer"] == "adamw" and r["source"] == "A"]
write(work / "x1s.csv", s1rows + extra)
(work / "x1cells.json").write_text(json.dumps({k: {"arm": v["arm"], "source": v["source"], "rotation": v["rotation"]} for k, v in c1.items()}), encoding="utf-8")
p, res = run("with1x", work / "x4s.csv", work / "camp.json", ("--x1-spectral", work / "x1s.csv", "--x1-spectral-cells", work / "x1cells.json"))
check("with 1x: exit 0", p.returncode == 0, p.stderr[-400:])
if res:
    pr = res["primary"]
    check("1x p05 := Muon: 0 [0, 0] in both sources", all(pr[f"300m/{s}/p05-muon"]["x1"]["estimate"] == 0 and pr[f"300m/{s}/p05-muon"]["x1"]["ci95"] == [0, 0] for s in "AM"))
    want = -reg["primary"]["300m/M/muon-adamw"]["x1"]["estimate"]
    check("1x p1 := AdamW, source M: estimate = -(registered Muon - AdamW at 1x)", abs(pr["300m/M/p1-muon"]["x1"]["estimate"] - want) < 1e-9)
    check("1x: the unlisted cell is reported, not read", res["cells_read"]["x1_spectral_cells_in_file_not_listed"] == ["another-grid-rate"])
    p0, r0 = run("happy_again", work / "x4s.csv", work / "camp.json")
    check("4x values do not depend on whether 1x is given",
          all(pr[k]["x4"] == r0["primary"][k]["x4"] for k in pr if k.endswith("-muon")))
p, _ = run("half1x", work / "x4s.csv", work / "camp.json", ("--x1-spectral", work / "x1s.csv"))
check("--x1-spectral without its cell list is refused", p.returncode != 0 and "together" in p.stderr, p.stderr[-200:])

print(f"{sum(checks)} of {len(checks)} checks pass")
sys.exit(0 if all(checks) else 1)
