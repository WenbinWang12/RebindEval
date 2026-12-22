"""Predeclared comparison points for the matched GSM8K replay."""
from bisect import bisect_left
import hashlib
import math
from pathlib import Path

TARGETS = (0.3, 0.1, 0.03, 0.01, 0.003)
ANCHORS = (100, 200, 300, 400, 500)
ARMS = ("adamw", "muon")
RATES = dict(adamw=3e-5, muon=3e-4)
SEED = 20261223
MICRO = 8
REVISION = "d78a42f79198603e614095753484a04c10c2b940"


def fit_bracket(probes, target):
    """First observed descent through target, with a weight in log NLL."""
    if (not probes or sorted(probes) != list(range(0, 10 * len(probes), 10))
            or not 0 < target < math.inf
            or any(not 0 < value < math.inf for value in probes.values())):
        raise ValueError("Expected positive finite NLLs on a complete 10-step grid")
    if probes[0] < target:
        return None
    for step in sorted(probes):
        y = probes[step]
        if y == target:
            return step, step, 0.
        if y < target:
            x = probes[step - 10]
            return step - 10, step, math.log(x / target) / math.log(x / y)
    return None


def cost_bracket(cumulative, budget):
    """Largest step under the cap, next step, and interpolation weight."""
    if (not cumulative or cumulative[0] != 0 or not 0 <= budget <= cumulative[-1]
            or any(type(x) is not int for x in cumulative)
            or any(x >= y for x, y in zip(cumulative, cumulative[1:]))):
        raise ValueError("Expected increasing integer FLOPs from zero and an in-range budget")
    hi = bisect_left(cumulative, budget)
    if cumulative[hi] == budget:
        return hi, hi, 0.
    lo = hi - 1
    return lo, hi, (budget - cumulative[lo]) / (cumulative[hi] - cumulative[lo])


def source_hashes():
    here = Path(__file__).resolve().parent
    files = [here / name for name in (
        "mathdata.py", "gsm8k_split.csv", "train.py", "evaluation.py", "worker.py", "report.py",
        "compute_budget.py", "matched_plan.py", "matched_train.py", "matched_worker.py",
        "matched_report.py")]
    files += [here.parent / "open_adamw_vt/train.py", here.parent / "e4f_code/vartrace/reuse/optim.py"]
    return {p.relative_to(here.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files}
