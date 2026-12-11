"""Prepare H4 smoke and formal registrations for the replacement H100X host.

The original registrar and per-budget runtime remain byte-identical. Override its
host table in memory, use fresh report/run paths, and verify that the scientific
configuration matches revision 3 before activating the registrations.
"""
import contextlib
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys

BASE = Path("/gemini/user/private")
ROOT = BASE / "RebindEval-frozen/e1x4_1p2b_h100x_20261205"
REPORTS = ROOT / "reports/RR_E1X4_H100X_REV4_20261211"
OLD_REPORTS = ROOT / "reports/RR_E1X4_H100X_REV3_20261207"
RUNS = BASE / "RebindEval-runs/e1x4_rev4_20261211"


@contextlib.contextmanager
def arguments(argv):
    old = sys.argv
    sys.argv = argv
    try:
        yield
    finally:
        sys.argv = old


def prepare(budget, phase, gpus):
    code = ROOT / f"scripts/h100x_{budget}_rev3_20261207"
    spec = importlib.util.spec_from_file_location(
        f"prepare_{budget}", code / "prepare_e1x4_4scale.py"
    )
    registrar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(registrar)
    old_host = registrar.HOSTS["h100x"]
    registrar.HOSTS["h100x"] = {
        **old_host, "hostname": socket.gethostname(), "gpus": gpus,
    }
    dataset = "E1long" if budget == "e1long" else "E1x4"
    smoke = phase == "SMOKE"
    path = Path(budget) / "smoke_h100x" if smoke else Path(f"main_{budget}")
    report = REPORTS / path
    run = RUNS / budget / phase.lower()
    run.mkdir(parents=True, exist_ok=False)
    with arguments([
        str(spec.origin), "--phase", phase, "--size", "1.2b", "--data-root",
        str(ROOT / f"data/rr_surface_v4_{dataset}"), "--source-manifest",
        str(ROOT / "reports/RR_VARTRACE_V1_20261024/EXPECTED_SOURCES_1.2b.json"),
        "--panel", str(ROOT / "data/rr_surface_v4_E1s_selection/probe_S.jsonl"),
        "--report", str(report), "--run-root", str(run), "--host", "h100x",
        "--microbatch", "4",
    ]):
        registrar.main()
    old = registrar.read(OLD_REPORTS / path / "CAMPAIGN.json")
    new = registrar.read(report / "CAMPAIGN.json")
    location_keys = {"created_utc", "report_root", "eval_root", "run_root",
                     "gate_path", "hosts", "cells"}
    assert all(new[k] == v for k, v in old.items() if k not in location_keys)
    assert len(new["cells"]) == len(old["cells"])
    for previous, current in zip(old["cells"], new["cells"], strict=True):
        assert {k: v for k, v in previous.items() if k != "run_dir"} == {
            k: v for k, v in current.items() if k != "run_dir"
        }


def main():
    helper = ROOT / "scripts/review_eval_20261020/surface_panels.py"
    digest = subprocess.check_output(["sha256sum", helper], text=True).split()[0]
    assert digest == "ab56ecc9cfff58044fe8e4ba314e0e20c99ee218b79957b344945e53c29a2d39"
    gpus = list(map(int, subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"], text=True
    ).split()))
    assert gpus
    for budget in ("e1long", "e1x4"):
        for phase in ("SMOKE", "E1"):
            prepare(budget, phase, gpus)


if __name__ == "__main__":
    main()
