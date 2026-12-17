"""Check each pending pair and publish a summary when both panels are complete."""
import argparse
import json
from pathlib import Path
import time

from compare import compare
from rescore import rescore


def collect(root, data, model, step):
    for arm in ("adamw", "muon"):
        folder = root / f"{model}_{arm}"
        if not (folder / f"step{step:04d}.json").is_file():
            return False
        if step == 682 and not (folder / "COMPLETE.json").is_file():
            return False
    rescore(data, root, model, step)
    result = compare(root, model, step)
    if result["differing_settings"]:
        raise ValueError(f"Unexpected difference in {result['differing_settings']}")
    final = root / f"{model}_step{step:04d}.json"
    tmp = final.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(final)
    print(final.name, result["probes"]["G2"]["valid"], flush=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--timeout", type=int, default=0, help="Maximum seconds to wait for paired evaluations")
    args = parser.parse_args()
    todo = [(m, step) for m in args.models for step in (64, 682)]
    deadline = time.monotonic() + args.timeout
    while todo:
        todo = [(m, s) for m, s in todo if not collect(args.root, args.data, m, s)]
        if todo:
            if time.monotonic() >= deadline:
                raise SystemExit(f"Unfinished evaluations {todo}")
            time.sleep(min(30, deadline - time.monotonic()))
