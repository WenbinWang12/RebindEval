"""Rehearsal of the role-wise 4-scale stack and queue on a scratch tree. No GPU, no real data, no real paths.

  python harness.py <pkg> <work>
    <pkg>/tools      the six files of todo/runtime/rolewise_4scale_20261205 (as committed)
    <pkg>/e1long     the shipped copy of scripts/rr_e1x4_4scale_20261205_e1long
    <pkg>/analysis   rolewise_primary.py (registered analysis)
    <pkg>/stub_run_e1.py

What differs from the real thing, all of it applied to COPIES under <work>:
  - the volume root string is replaced by <work>/root in the six tools;
  - the python paths and the two sleeps of the queue script are replaced (local python, 1 s and 2 s);
  - the expected sha of the 130M role-wise contract in the build script is replaced by the sha of a stand-in
    (the real file is not on this machine), and the base stack is a copy of the e1long stack;
  - run_e1.py is the rehearsal stub.
Everything else runs unmodified: build, prepare, gate, smoke_summary_e1.py, smoke check, pruner, queue, analysis.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REAL = "/research/nfs_liu_1736/wang.21020/Muon_reasoning"
RW_SHA = "a6fc24b3577d25da762c8b5609252e073a027c1e7f06638bf1ce38c9591fdd80"
pkg, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
root = work / "root"
PY = sys.executable
results = []


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, d):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(d, indent=2) + "\n")


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("%s  %s%s" % ("ok  " if ok else "FAIL", name, ("  | " + str(detail)) if detail else ""), flush=True)


def run(cmd, env=None, cwd=None, timeout=600):
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=cwd, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr).strip()


# ---------------------------------------------------------------- scratch volume
assert not work.exists(), work
scripts = root / "scripts"
stub = (pkg / "stub_run_e1.py").read_bytes()
for name in ("rr_e1x4_4scale_20261205", "rr_e1x4_4scale_20261205_e1long"):
    shutil.copytree(pkg / "e1long", scripts / name)
    (scripts / name / "run_e1.py").write_bytes(stub)
base = scripts / "rr_e1x4_4scale_20261205"
(scripts / "rr_surface_v4_e1s_20261021").mkdir()
shutil.copyfile(base / "surface_contract.py", scripts / "rr_surface_v4_e1s_20261021/surface_contract.py")
text = (base / "surface_contract.py").read_text()
assert text.count('PROTOCOL = "RR-surface-v4-E1long"') == 1
(scripts / "rr_rolewise_20261202").mkdir()
(scripts / "rr_rolewise_20261202/surface_contract.py").write_text(
    text.replace('PROTOCOL = "RR-surface-v4-E1long"', 'PROTOCOL = "RR-rolewise-v1"'))
standin = sha(scripts / "rr_rolewise_20261202/surface_contract.py")

tools = work / "tools"
tools.mkdir()
for p in sorted((pkg / "tools").iterdir()):
    t = p.read_text(encoding="utf-8")
    n_root = t.count(REAL)
    t = t.replace(REAL, str(root))
    if p.name == "build_rolewise_4scale_stack.py":
        assert t.count(RW_SHA) == 1
        t = t.replace(RW_SHA, standin)
    if p.name == "RUN_ROLEWISE_QUEUE.sh":
        for real_py in ("/local/scratch2/wang.21020/Muon_reasoning/venv/bin/python",
                        "/local/scratch/wang.21020/Muon_reasoning/venv/bin/python"):
            assert t.count("PY=" + real_py) == 1
            t = t.replace("PY=" + real_py, "PY=" + PY)
        assert t.count("PRUNE_EVERY=300") == 1 and t.count("do sleep 300; done") == 1
        t = t.replace("PRUNE_EVERY=300", "PRUNE_EVERY=1").replace("do sleep 300; done", "do sleep 2; done")
    (tools / p.name).write_text(t, encoding="utf-8")
    print("patched copy %-34s root strings replaced: %d" % (p.name, n_root))
check("no real volume path left in the patched copies",
      not any(REAL in p.read_text(encoding="utf-8") for p in tools.iterdir()))

data = root / "data/rr_rolewise_v1"
(data / "schedules").mkdir(parents=True)
families = ["F%02d" % i for i in range(12)]
primary, secondary = families[:10], families[:7]
files = {}


def put(key, rel, body, rows=None):
    (data / rel).write_text(body)
    files[key] = {"path": rel, "sha256": sha(data / rel)}
    if rows is not None:
        files[key]["rows"] = rows


put("train", "train.jsonl", "".join(json.dumps({"id": i}) + "\n" for i in range(50)), 50)
for name in ("M", "G1", "G2"):
    put("probe_" + name, "probe_%s.jsonl" % name, "".join(json.dumps({"p": name, "i": i}) + "\n" for i in range(9)), 9)
schedule_meta = {}
for rotation in range(4):
    for seed in (20261021, 20261022, 20261023):
        key = "schedule_k%d_s%d" % (rotation, seed)
        put(key, "schedules/%s.jsonl" % key, json.dumps({"k": rotation, "s": seed}) + "\n", 682 * 64)
        schedule_meta[key] = {"rotation": rotation, "seed": seed, "events": 682 * 64, "steps": 682, "quotas": {}}
put("plan", "family_surface_plan.json", json.dumps({"families": {
    f: {"supports_full_contrast": f in primary, "in_original_rule_subset": f in secondary} for f in families}}))
put("eval_plan", "eval_plan.json", "{}")
dev = root / "data/rr_surface_v3_SC_o20261022/dev_seen.jsonl"
dev.parent.mkdir(parents=True)
dev.write_text('{"dev": 1}\n')
write(data / "manifest.json", {
    "protocol": "RR-rolewise-v1", "status": "pass", "levels": [10240, 512, 128, 32],
    "train": {"path": str(data / "train.jsonl"), "sha256": files["train"]["sha256"], "rows": 50},
    "dev": {"path": str(dev), "sha256": sha(dev)},
    "rolewise_name_plan_sha256": "7f00619c" + "0" * 56,
    "moved_fraction": {f: 0.5 for f in families},
    "full_contrast_families": primary, "original_rule_subset": secondary,
    "all_probe_gold_official_verified": True, "no_training_row_contains_a_held_out_pair": True,
    "files": files, "schedules": schedule_meta})
for size in ("300m", "520m", "1.2b"):
    src = {}
    for label, opt in (("A", "adamw"), ("M", "muon")):
        d = root / "models" / ("%s_%s_4" % (opt, size))
        d.mkdir(parents=True)
        src[label] = {"path": str(d)}
    write(root / "reports/RR_VARTRACE_V1_20261024" / ("EXPECTED_SOURCES_%s.json" % size), {"sources": src})
for k in ("A_adamw", "M_muon"):
    write(root / "reports/RR_SURFACE_V4_E1S_20261021" / ("STOP_EQUIV_%s.json" % k), {"status": "pass"})

# ---------------------------------------------------------------- build
rc, out = run([PY, "-I", str(tools / "build_rolewise_4scale_stack.py"), "--tools", str(tools)])
check("build the stack", rc == 0, out[-300:])
stack = scripts / "rr_rolewise_4scale_20261205"
manifest = read(stack / "TRAINER_CODE_SHA256.json")
check("trainer self-check list matches the built files (what train_surface.py verifies at start)",
      all(sha(stack / rel) == want for rel, want in manifest["files"].items()), len(manifest["files"]))
check("contract in the stack is the role-wise one and the list says so",
      sha(stack / "surface_contract.py") == standin == manifest["files"]["surface_contract.py"]
      == manifest["rolewise_contract"]["sha256"])
check("evaluator is the one that reads the protocol from the contract",
      sha(stack / "surface_eval_scale_opfix.py") == "b2c9f67bc24d7484e38dbacec7948c8d238d605b510e69cd199855e643aa2dd7"
      and "from surface_contract import" in (stack / "surface_eval_scale_opfix.py").read_text())
prov = read(stack / "RUNTIME_PROVENANCE.json")
check("provenance lists every file with its present hash",
      all(sha(stack / f["path"]) == f["sha256"] for f in prov["files"]) and len(prov["files"]) == 15, len(prov["files"]))
rc, out = run([PY, "-I", str(tools / "build_rolewise_4scale_stack.py"), "--tools", str(tools)])
check("build refuses to run twice", rc != 0 and "FileExistsError" in out)

# ---------------------------------------------------------------- registration content (scratch report)
dry = work / "dry"


def prepare(phase, size, host, report):
    return run([PY, "-I", str(stack / "prepare_rolewise_4scale.py"), "--phase", phase, "--size", size,
                "--source-manifest", str(root / "reports/RR_VARTRACE_V1_20261024" / ("EXPECTED_SOURCES_%s.json" % size)),
                "--report", str(report), "--run-root", str(work / "dryruns" / report.name), "--host", host])


LR = {"300m": {"A": {"adamw": 3e-4, "muon": 1e-3}, "M": {"adamw": 1e-5, "muon": 1e-4}},
      "520m": {"A": {"adamw": 3e-5, "muon": 1e-3}, "M": {"adamw": 1e-5, "muon": 3e-4}},
      "1.2b": {"A": {"adamw": 3e-5, "muon": 1e-3}, "M": {"adamw": 1e-5, "muon": 1e-4}}}
reference = read(pkg / "reference_campaign.json")
for size, host in (("300m", "h200"), ("520m", "h100"), ("1.2b", "h100")):
    for phase in ("SMOKE", "E1"):
        rep = dry / size / ("%s_%s" % ("smoke" if phase == "SMOKE" else "main", host))
        rc, out = prepare(phase, size, host, rep)
        if rc:
            check("prepare %s %s" % (phase, size), False, out[-400:])
            continue
        c = read(rep / "CAMPAIGN.json")
        cells = c["cells"]
        if phase == "E1":
            want = {(s, o, k, seed): LR[size][s][o] for s in "AM" for o in ("adamw", "muon")
                    for k in (0, 2) for seed in (20261021, 20261022)}
            got = {(x["source"], x["optimizer"], x["rotation"], x["order_seed"]): x["main_lr"] for x in cells}
            ok = (got == want and len(cells) == 16 and len(c["units"]) == 8
                  and all(x["steps"] == 682 and x["eval_steps"] == [20, 30, 45, 70, 100, 150, 220, 320, 460, 682]
                          and x["worker_eval_steps"] == x["eval_steps"] for x in cells)
                  and all(len(u["cells"]) == 2 and {cells_by["optimizer"] for cells_by in cells if cells_by["id"] in u["cells"]}
                          == {"adamw", "muon"} for u in c["units"]))
        else:
            ok = (len(cells) == 2 and [x["source"] for x in cells] == ["M", "M"]
                  and all(abs(x["main_lr"] - 0.3 * LR[size]["M"][x["optimizer"]]) < 1e-12 and x["steps"] == 4
                          and x["eval_steps"] == [2, 4] and x["rotation"] == 0 and x["order_seed"] == 20261021
                          for x in cells))
        ok = ok and list(c["hosts"]) == [host] and c["hosts"][host]["microbatch"] == (4 if size == "1.2b" else 16) \
            and c["size"] == size and len(c["rolewise"]["primary_families"]) == 10 \
            and all(x["schedule"] == "schedules/schedule_k%d_s%d.jsonl" % (x["rotation"], x["order_seed"]) for x in cells) \
            and all(x["source_path"].endswith(("adamw" if x["source"] == "A" else "muon") + "_%s_4" % size) for x in cells)
        check("registration %s %s on %s: %d cells, ids like %s" % (phase, size, host, len(cells), cells[0]["id"]), ok)
        if phase == "E1" and size == "1.2b":
            mine, ref = set(c), set(reference)
            needs = {"cells", "gate_path", "hosts", "phase", "report_root", "run_root", "units", "code_files", "data_files",
                     "data_root", "dev_path", "root", "source_manifest_path", "train_path", "wandb_entity", "wandb_group",
                     "wandb_project", "eval_root", "probes", "trainer_protocol", "evaluator", "wandb_mode"}
            check("every campaign field the driver, worker, summary and evaluator read is present", needs <= mine,
                  sorted(needs - mine))
            check("every cell field of the registered E1X4 campaign is present",
                  set(reference["cells"][0]) <= set(cells[0]), sorted(set(reference["cells"][0]) - set(cells[0])))
            print("     fields only in the E1X4 reference:", sorted(ref - mine))
            print("     fields only in the role-wise campaign:", sorted(mine - ref))
            print("     host entry:", c["hosts"][host] == dict(reference["hosts"]["h200"], **{
                k: c["hosts"][host][k] for k in ("hostname", "gpus", "python")}),
                "| unit entry keys equal:", set(c["units"][0]) == set(reference["units"][0]))
rc, out = prepare("SMOKE", "300m", "h200", dry / "300m" / "smoke_h200")
check("prepare refuses to rewrite a registered campaign", rc != 0 and "never rewritten" in out)


def gate(campaign, smoke_root):
    return run([PY, "-I", str(stack / "gate_rolewise_4scale.py"), "--campaign", str(campaign), "--smoke-root", str(smoke_root)])


rc, out = gate(dry / "520m/main_h100/CAMPAIGN.json", dry / "520m")
check("main gate refuses when there is no smoke", rc != 0 and "no passing role-wise smoke" in out, out[-120:])
check("a refused gate writes nothing", not (dry / "520m/main_h100/EXECUTION_GATE.json").exists())

# ---------------------------------------------------------------- the queue, end to end
queue = tools / "RUN_ROLEWISE_QUEUE.sh"
camp = root / "reports/RR_ROLEWISE_4SCALE_20261205"
env = dict(os.environ, STUB_CELL_SECONDS="0.6")


def log(host):
    return (camp / ("queue_%s.log" % host)).read_text()


def verify_all(report):
    c, g = read(report / "CAMPAIGN.json"), read(report / "EXECUTION_GATE.json")
    return all(sha(e["path"]) == e["sha256"] for e in c["code_files"] + c["data_files"] + g["evidence"])


# S1: h200 300m, with a process named like that host's E1X4 queue alive for a few seconds
fake = work / "RUN_QUEUE_H200_V2.sh"
fake.write_text("sleep 7\n")
blocker = subprocess.Popen(["bash", str(fake)])
t0 = time.time()
rc, out = run(["bash", str(queue), "h200", "300m"], env=env)
waited = time.time() - t0
blocker.wait()
text = log("h200")
print("----- queue_h200.log\n" + text.rstrip() + "\n-----")
check("S1 queue h200 300m ends with rc 0 and 'complete'", rc == 0 and "role-wise queue h200 complete" in text, out[-300:])
check("S1 it waited for the process named RUN_QUEUE_H200_V2.sh", waited >= 7 and "is no longer running" in text, "%.1fs" % waited)
smoke, main = camp / "300m/smoke_h200", camp / "300m/main_h200"
check("S1 smoke summary (unmodified smoke_summary_e1.py) and role-wise smoke check both pass",
      read(smoke / "SMOKE_SUMMARY.json")["status"] == "pass" and read(smoke / "ROLEWISE_SMOKE_CHECK.json")["status"] == "pass")
chk = read(smoke / "ROLEWISE_SMOKE_CHECK.json")
check("S1 smoke check looked at 2 cells x 2 steps x 20 role-wise units",
      len(chk["checked"]) == 4 and all(x["rolewise_units_with_rows"] == 20 for x in chk["checked"]))
g = read(main / "EXECUTION_GATE.json")
check("S1 main gate passed on this host class with the smoke files as evidence",
      g["status"] == "pass" and g["smoke_passed_host_classes"] == ["h200"]
      and {Path(e["path"]).name for e in g["evidence"]} >= {"SMOKE_SUMMARY.json", "ROLEWISE_SMOKE_CHECK.json", "CAMPAIGN.json"})
mc = read(main / "CAMPAIGN.json")
receipts = sorted(main.glob("workers/*/CHECKPOINTS_PRUNED.json"))
left = sorted(Path(mc["run_root"]).rglob("checkpoint-*.pt"))
check("S1 all 16 main cells pruned, no checkpoint left, three names and one inode per receipt",
      len(receipts) == 16 and not left and all(len(read(r)["removed"]) == 3
                                               and len({x["inode"] for x in read(r)["removed"]}) == 1 for r in receipts))
check("S1 ledgers, metrics, recipe, run manifest and weights index kept in every run directory",
      all({"ACTUAL_CONSUMPTION.json", "metrics.json", "recipe.json", "run_manifest.json", "weights_index.json"}
          == {p.name for p in Path(x["run_dir"]).iterdir()} for x in mc["cells"]))
finished = read(main / "RUN_STATE_h200.json")["finished"]
early = sum(1 for r in receipts if read(r)["time"] < finished - 1.0)
check("S1 pruning ran beside the driver, not only at the end", early >= 8, "%d of 16 receipts written before the driver ended" % early)
check("S1 smoke checkpoints pruned after the summary", len(list(smoke.glob("workers/*/CHECKPOINTS_PRUNED.json"))) == 2
      and not list(Path(read(smoke / "CAMPAIGN.json")["run_root"]).rglob("checkpoint-*.pt")))
check("S1 every registered file and every gate evidence file still has its registered hash",
      verify_all(smoke) and verify_all(main))
rc, out = run([PY, "-I", str(pkg / "analysis/rolewise_primary.py"), str(main), "--out", str(work / "primary.json")])
res = read(work / "primary.json") if (work / "primary.json").exists() else {}
check("S1 the registered rolewise_primary.py reads the main report directory: 16 of 16 cells",
      rc == 0 and res.get("cells_complete") == 16 and res.get("cells_total") == 16, out[-300:] if rc else "")

# S2: restart of the same queue
before = {str(p): p.stat().st_mtime_ns for p in list(main.rglob("*.json")) + list(smoke.rglob("*.json"))
          if not p.name.startswith("RUN_STATE")}
rc, out = run(["bash", str(queue), "h200", "300m"], env=env)
text2 = log("h200")[len(text):]
after = {str(p): p.stat().st_mtime_ns for p in list(main.rglob("*.json")) + list(smoke.rglob("*.json"))
         if not p.name.startswith("RUN_STATE")}
check("S2 restart: smoke not repeated, main returns complete, rc 0",
      rc == 0 and "already passed; not repeated" in text2 and "status=complete" in text2 and "queue h200 complete" in text2,
      text2.strip().splitlines()[-3:])
check("S2 restart rewrote no registration, gate, summary, evaluation or receipt", before == after)

# S3: a failing cell at 520m stops the queue before 1.2b
env3 = dict(env, STUB_FAIL_CELL="rolewise-520m-M-muon-k0-o21")
rc, out = run(["bash", str(queue), "h100", "520m 1.2b"], env=env3)
text = log("h100")
print("----- queue_h100.log (S3)\n" + text.rstrip() + "\n-----")
m520 = camp / "520m/main_h100"
mc = read(m520 / "CAMPAIGN.json")
done_cells = [x for x in mc["cells"] if (m520 / "workers" / x["id"] / "STATUS.json").exists()
              and read(m520 / "workers" / x["id"] / "STATUS.json")["status"] == "complete"]
failed_run = Path(mc["run_root"]) / "rolewise-520m-M-muon-k0-o21"
check("S3 queue stops at E1 520m with rc 1 and never registers 1.2b",
      rc == 1 and "STOP at E1 520m" in text and "status=failed" in text and not (camp / "1.2b").exists())
check("S3 the cells finished before the failure are pruned, the failed cell's checkpoint is left alone",
      len(done_cells) > 0 and all((m520 / "workers" / x["id"] / "CHECKPOINTS_PRUNED.json").exists() for x in done_cells)
      and len(list(failed_run.glob("checkpoint-*.pt"))) == 3
      and not (m520 / "workers/rolewise-520m-M-muon-k0-o21/CHECKPOINTS_PRUNED.json").exists(),
      "%d complete cells" % len(done_cells))

# S4: evaluations without the held-out unit stop at the smoke
shutil.rmtree(camp / "1.2b", ignore_errors=True)
env4 = dict(env, STUB_DROP_UNIT="1")
(camp / "queue_h100.log").rename(camp / "queue_h100.S3.log")
rc, out = run(["bash", str(queue), "h100", "1.2b"], env=env4)
text = log("h100")
print("----- queue_h100.log (S4)\n" + text.rstrip() + "\n-----")
s12 = camp / "1.2b/smoke_h100"
check("S4 missing held-out unit: smoke check fails, queue stops at SMOKE, no main campaign, smoke checkpoints kept",
      rc == 1 and "role-wise smoke check 1.2b status=fail" in text and "STOP at SMOKE 1.2b" in text
      and not (camp / "1.2b/main_h100").exists()
      and len(list(Path(read(s12 / "CAMPAIGN.json")["run_root"]).rglob("checkpoint-*.pt"))) == 6
      and read(s12 / "ROLEWISE_SMOKE_CHECK.json")["problems"][0].endswith("G2_heldout_pairs absent or empty"))

# S5: a passing smoke of another size, or of another host class, cannot open a main gate
rc, out = gate(dry / "520m/main_h100/CAMPAIGN.json", camp / "300m")
check("S5 main gate at 520m refuses the passing 300m smoke", rc != 0 and "no passing role-wise smoke" in out, out[-110:])
rc, out = prepare("E1", "300m", "h100", dry / "300m/main_h100")
rc, out = gate(dry / "300m/main_h100/CAMPAIGN.json", camp / "300m")
check("S5 main gate for h100 at 300m refuses the smoke that passed on h200", rc != 0 and "found ['h200']" in out, out[-110:])
rc, out = gate(dry / "520m/main_h100/CAMPAIGN.json", camp / "520m")
check("S5 main gate at 520m accepts the passing 520m h100 smoke", rc == 0 and '"status": "pass"' in out, out[-200:])
rc, out = gate(dry / "520m/main_h100/CAMPAIGN.json", camp / "520m")
check("S5 gate refuses to overwrite a written gate", rc != 0 and "refusing to overwrite" in out)

# pruner guards
rc, out = run([PY, "-I", str(stack / "prune_complete_cells.py"), "--campaign", str(s12 / "CAMPAIGN.json")])
check("pruner refuses a smoke campaign without --smoke", rc != 0 and "only with --smoke" in out)
rc, out = run([PY, "-I", str(stack / "prune_complete_cells.py"), "--campaign", str(s12 / "CAMPAIGN.json"), "--smoke"])
check("pruner refuses a smoke whose role-wise check failed", rc != 0 and "not pass; nothing pruned" in out, out[-90:])
rc, out = run([PY, "-I", str(stack / "prune_complete_cells.py"), "--campaign", str(m520 / "CAMPAIGN.json"),
               "--watch", "1", "--until-pid", "999999999"], timeout=30)
check("pruner with a pid that does not exist makes one pass and returns", rc == 0)

print("\n%d checks, %d failed" % (len(results), results.count(False)))
sys.exit(1 if False in results else 0)
