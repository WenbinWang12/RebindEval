"""Audit stored generations against the original VarTrace source and scorers."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "e4f_code" / "vartrace"), str(HERE.parent / "analysis")]
import vt_generate
import vt_rescore
import vt_task

HASHES = {
    "M": "e97d157237718c55d4a05cd8e4b8d305a80c8128c76efbd35c0b30133cfd34ff",
    "G1": "808f2ed1115d7528f2c3cd0a4c231d4dd21666d75954f48b4729d895ea82bec5",
    "G2": "e7913e5564734889ed7a67855e7477eb31583b131e83d7831dafd5290a89b5cf",
}


def rescore(data, records, name, step, *, selected=None):
    fams = vt_rescore.family_maps(vt_task, vt_generate)
    count = 0
    for panel, digest in HASHES.items():
        raw = (data / f"probe_{panel}.jsonl").read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Panel mismatch for {panel}")
        bank = {}
        parents = set()
        for line in raw.splitlines():
            row = json.loads(line)
            fid = row["family_id"]
            if step == 64 and (row["parent_id"] in parents or
                               sum(r["family_id"] == fid for r in bank.values()) >= 2):
                continue
            parents.add(row["parent_id"])
            bank[row["id"]] = row
        for arm in (("base",) if step == 0 else ("adamw", "muon")):
            file = records / (selected[arm] if selected else f"{name}_{arm}") / f"step{step:04d}_{panel}.jsonl"
            seen = set()
            for line in file.read_bytes().splitlines():
                rec = json.loads(line)
                row = bank[rec["id"]]
                text = rec["generated_text"]
                label, _ = vt_rescore.score(row, text, fams[row["family_id"]])
                check = vt_task.check(row, text)
                if (rec["id"] in seen or rec["valid"] != (label == "valid")
                        or rec["exact"] != check["solution_correct"]
                        or rec["answer"] != check["answer_correct"]
                        or rec["predicted_answer"] != check["predicted_answer"]
                        or rec["gold_answer"] != row["answer"]
                        or any(rec[k] != row[k] for k in ("parent_id", "family_id", "tier"))):
                    raise ValueError(f"Conflicting score or identity for {arm} {rec['id']}")
                seen.add(rec["id"])
                count += 1
            if seen != bank.keys():
                raise ValueError(f"Missing rows in {file}")
    print(json.dumps(dict(model=name, step=step, checked=count, conflicts=0, probes_sha256=HASHES)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("model")
    parser.add_argument("--step", type=int, required=True, choices=(0, 64, 682))
    args = parser.parse_args()
    rescore(args.data, args.records, args.model, args.step)
