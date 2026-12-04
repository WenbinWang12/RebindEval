"""Delete the trainer checkpoints of role-wise 4-scale cells that are finished and fully scored.

Why: the run roots are on a shared volume. A finished cell keeps one checkpoint (model and optimizer state, under
three hard-linked names) of about 6 GB at 300M and four times that at 1.2B; 48 cells do not fit beside the other
campaigns. The role-wise design registers no use of the trained weights after scoring: no dW spectrum, no export.
AMENDMENT_ROLEWISE_4SCALE_20261205.md records the decision before the first run.

A cell is pruned only if its STATUS.json says complete AND every registered evaluation step has a COMPLETE.json with
status pass. Only files named checkpoint-*.pt directly inside the cell's registered run_dir are removed; the
consumption ledger, metrics, recipe, run manifest and weights index stay. A receipt is written to the worker
directory and a pruned cell is never visited again.

For a SMOKE campaign pass --smoke, and run it only after SMOKE_SUMMARY.json and ROLEWISE_SMOKE_CHECK.json both say
pass (the summary requires the final checkpoint to exist when it runs); this refuses otherwise.

  --watch N        keep going, sleeping N seconds between passes
  --until-pid P    with --watch: stop once process P (the driver) is gone, after one more pass. Without it the
                   watch stops when the driver's RUN_STATE reports a terminal status; a state file left by an
                   earlier driver session would end that early, so the queue passes the driver's pid.
"""
import argparse
import json
import time
from pathlib import Path


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def one_pass(campaign, report):
    pruned = []
    for cell in campaign["cells"]:
        worker = report / "workers" / cell["id"]
        receipt = worker / "CHECKPOINTS_PRUNED.json"
        status_path = worker / "STATUS.json"
        if receipt.exists() or not status_path.exists():
            continue
        if read(status_path).get("status") != "complete":
            continue
        scored = []
        for step in cell["eval_steps"]:
            done = Path(campaign["eval_root"]) / cell["id"] / ("step%04d" % step) / "COMPLETE.json"
            scored.append(done.exists() and read(done).get("status") == "pass")
        if not all(scored):
            continue
        run = Path(cell["run_dir"])
        assert run.is_dir() and run.name == cell["id"] and str(run).startswith(campaign["run_root"]), run
        files = sorted(p for p in run.glob("checkpoint-*.pt") if p.is_file())
        removed = [{"name": p.name, "bytes": p.stat().st_size, "inode": p.stat().st_ino} for p in files]
        for p in files:
            p.unlink()
        kept = sorted(p.name for p in run.iterdir())
        receipt.write_text(json.dumps({
            "cell": cell["id"], "time": time.time(), "removed": removed, "kept": kept,
            "evaluation_steps_passed": cell["eval_steps"],
            "rule": "complete and every registered step scored; AMENDMENT_ROLEWISE_4SCALE_20261205.md"}, indent=2) + "\n",
            encoding="utf-8")
        pruned.append(cell["id"])
    return pruned


def terminal(report):
    states = [read(p).get("status") for p in report.glob("RUN_STATE_*.json")]
    return bool(states) and all(s in ("complete", "failed") for s in states)


def proc_start(pid):
    """Start time (clock ticks since boot) of process pid; None if it is gone or has exited but is not yet reaped.

    Linux /proc. The start time is compared, not just the pid, so a pid reused by an unrelated process after the
    driver ended cannot keep the watch alive.
    """
    try:
        fields = Path("/proc/%d/stat" % pid).read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    return None if fields[0] == "Z" else fields[19]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--watch", type=int, default=0)
    ap.add_argument("--until-pid", type=int, default=0)
    args = ap.parse_args()
    campaign = read(args.campaign)
    assert campaign["extension"] == "ROLEWISE_4SCALE"
    report = Path(campaign["report_root"])
    if campaign["phase"] == "SMOKE":
        if not args.smoke:
            raise SystemExit("a SMOKE campaign is pruned only with --smoke")
        for name in ("SMOKE_SUMMARY.json", "ROLEWISE_SMOKE_CHECK.json"):
            if read(report / name)["status"] != "pass":
                raise SystemExit("%s is not pass; nothing pruned" % name)
    elif args.smoke:
        raise SystemExit("--smoke given for a main campaign")
    born = proc_start(args.until_pid) if args.until_pid else None
    while True:
        # read before the pass, so that whatever finished just before the driver ended is still pruned
        done = (born is None or proc_start(args.until_pid) != born) if args.until_pid else terminal(report)
        pruned = one_pass(campaign, report)
        if pruned:
            print(json.dumps({"time": time.strftime("%F %T"), "pruned": pruned}), flush=True)
        if not args.watch or done:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
