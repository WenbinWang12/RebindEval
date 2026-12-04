"""Per-host driver for a VarTrace-v2 campaign (run_e1.py of v1 launching worker_vt2.py; one instance per host class).

A unit is (source, rotation, order seed) with both optimizers; a driver claims a whole
unit atomically on the shared filesystem (O_EXCL), so the AdamW/Muon pair always runs on
one host type. A host claims only with at least hosts[...]["min_free_to_claim"] free GPUs
(H100: 2, because its GPUs are shared with other users and a second cell could wait
indefinitely). Cells of claimed units start on any registered GPU of this host that is
free (< 1 GiB used, not locked by our jobs, never another user's GPU). Fail closed: after any failed cell the
driver stops claiming, waits for its running cells and exits non-zero. A worker that finds its GPU
taken between the probe and the launch exits 75 (deferred) and the cell is re-queued, not failed.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, d):
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(d, indent=2) + "\n")
    os.replace(tmp, p)


def locked(gpu):
    with open(f"/tmp/rr_surface_gpu{gpu}.lock", "a") as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        return False


def free_gpus(allowed):
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used",
                                   "--format=csv,noheader,nounits"], text=True).strip().splitlines()
    used = {int(i): int(m) for i, m in (line.split(", ") for line in out)}
    return [g for g in allowed if used.get(g, 1 << 30) < 1024 and not locked(g)]


def cell_done(report, cell):
    status = report / "workers" / cell["id"] / "STATUS.json"
    return status.exists() and read(status)["status"] == "complete"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--campaign-sha256", required=True)
    ap.add_argument("--host-class", required=True)
    args = ap.parse_args()
    if sha(args.campaign) != args.campaign_sha256:
        raise ValueError("campaign differs from the reviewed registration")
    campaign = read(args.campaign)
    host = campaign["hosts"][args.host_class]
    if socket.gethostname() != host["hostname"]:
        raise ValueError("wrong host for this host class")
    gate = read(campaign["gate_path"])
    if gate["status"] != "pass" or gate["campaign_sha256"] != args.campaign_sha256:
        raise ValueError("execution gate missing or for a different campaign")
    if campaign["phase"] != "SMOKE" and args.host_class not in gate["smoke_passed_host_classes"]:
        raise ValueError("this host class has no passing smoke for the frozen trainer")
    report = Path(campaign["report_root"])
    claims = report / "claims"
    claims.mkdir(exist_ok=True)
    state_path = report / f"RUN_STATE_{args.host_class}.json"
    state = read(state_path) if state_path.exists() else {"campaign_sha256": args.campaign_sha256, "jobs": []}
    state.update(status="running", pid=os.getpid(), started=time.time())
    write(state_path, state)
    cells = {c["id"]: c for c in campaign["cells"]}
    units = sorted(campaign["units"], key=lambda u: u["launch_order"])
    worker = Path(__file__).parent / "worker_vt2.py"
    run_root = Path(campaign["run_root"])
    mine = [u for u in units if (claims / f"{u['id']}.json").exists()
            and read(claims / f"{u['id']}.json")["host_class"] == args.host_class]
    pending = [cells[c] for u in mine for c in u["cells"] if not cell_done(report, cells[c])]
    running = {}
    failed = False
    while True:
        for gpu, (cell, proc, stream, log) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            stream.close()
            del running[gpu]
            state["jobs"].append({"cell": cell["id"], "gpu": gpu, "returncode": rc, "log": str(log),
                                  "finished": time.time(), "deferred": rc == 75})
            write(state_path, state)
            if rc == 75:   # GPU taken just before launch (by another user or another of our drivers): retry later
                pending.insert(0, cell)
                continue
            failed = failed or rc != 0
        if failed:
            if not running:
                state["status"] = "failed"
                write(state_path, state)
                raise SystemExit("a cell failed; driver stopped (see RUN_STATE and worker logs)")
            time.sleep(30)
            continue
        available = [g for g in free_gpus(host["gpus"]) if g not in running]
        disk_ok = shutil.disk_usage(run_root).free >= 60 * 1024 ** 3
        if len(available) >= host["min_free_to_claim"] and disk_ok and not pending:
            for unit in units:
                path = claims / f"{unit['id']}.json"
                if path.exists():
                    continue
                try:
                    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o640)
                except FileExistsError:
                    continue
                with os.fdopen(fd, "w") as f:
                    json.dump({"unit": unit["id"], "host_class": args.host_class,
                               "hostname": socket.gethostname(), "driver_pid": os.getpid(),
                               "time": time.time()}, f)
                pending.extend(cells[c] for c in unit["cells"])
                break
        while available and disk_ok and pending:
            cell = pending.pop(0)
            gpu = available.pop(0)
            log = report / "workers" / f"{cell['id']}-worker.{int(time.time())}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            stream = log.open("x")
            proc = subprocess.Popen([sys.executable, str(worker), "--campaign", str(args.campaign),
                                     "--cell", cell["id"], "--gpu", str(gpu), "--host-class", args.host_class],
                                    stdout=stream, stderr=subprocess.STDOUT, cwd=worker.parent,
                                    start_new_session=True)
            running[gpu] = (cell, proc, stream, log)
            state["jobs"].append({"cell": cell["id"], "gpu": gpu, "started": time.time(), "log": str(log)})
            write(state_path, state)
            time.sleep(20)   # let the job allocate before the next free-GPU probe
        all_claimed = all((claims / f"{u['id']}.json").exists() for u in units)
        if all_claimed and not pending and not running:
            state["status"] = "complete"
            state["finished"] = time.time()
            write(state_path, state)
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
