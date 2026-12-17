"""Create a snapshot and a final CPU-only report for a bounded overnight run."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import traceback

from expand_worker import pending
from grid_report import save
from plot_scan import chart
from report_all import report
from sources import MODELS


def main(root, data, out, hours, poll_seconds=300):
    deadline = time.monotonic() + hours * 3600
    last = None
    out.mkdir(exist_ok=True, parents=True)
    while True:
        try:
            remaining = [f"{folder.name}/{key}" for m in MODELS for folder, key in pending(root, m)]
            problems = [str(p.relative_to(root)) for d in ("grid", "replicate")
                        for p in (root / d).glob("*.FAILED")]
            runs = sum(1 for d in ("grid", "replicate") for _ in (root / d).glob("*/COMPLETE.json"))
            end = time.monotonic() >= deadline
            if not remaining or end or last is None or runs != last:
                report(root / "grid", data, out)
                chart(out)
                last = runs
                models = json.loads((out / "scan.json").read_bytes())["models"]
                repeats = sum("replicate" in m for m in models.values())
                state = "running"
                if repeats == len(MODELS) and not problems:
                    state = "complete"
                elif not remaining or end:
                    state = "partial"
                files = {name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                         for name in ("SCAN.md", "scan.json", "scan.png", "scan.pdf")}
                info = dict(state=state, time_utc=datetime.now(timezone.utc).isoformat(),
                            repeats=repeats, outstanding=remaining, failed=problems, sha256=files)
                save(out / "status.json", info)
                print(info, flush=True)
                if state != "running":
                    return
        except Exception:
            traceback.print_exc()
            if time.monotonic() >= deadline:
                raise
        time.sleep(poll_seconds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "data", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--hours", type=float, default=10)
    p.add_argument("--poll-seconds", type=int, default=300)
    main(**vars(p.parse_args()))
