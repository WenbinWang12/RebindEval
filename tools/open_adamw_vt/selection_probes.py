"""Include the held-out VarTrace S panel in final learning-rate sweep evaluations."""
import hashlib
import importlib.util
from pathlib import Path

import probes


S_SHA256 = "652e0e87db952c5fa63ea5e6a0c6db5d92587c02de87553435c15298570a944b"


def _record(row, text, eos, families):
    record = probes._record(row, text, eos, families)
    if row["probe"] == "S":
        record.update(selection_condition=row["selection_condition"], probe_unit=row["probe_unit"])
    return record


def evaluate_with_val(model, tokenizer, data_dir, out_dir, step, quick):
    """Preserve the original batches, appending eight full S batches only at step 682."""
    if quick or step != 682:
        return probes.evaluate(model, tokenizer, data_dir, out_dir, step, quick)
    raw = (Path(data_dir) / "probe_S.jsonl").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != S_SHA256:
        raise ValueError("VarTrace selection panel SHA256 mismatch")

    # The frozen evaluator takes its panel sizes and record builder from module
    # globals. Load a private instance so a sweep never mutates the pilot evaluator.
    spec = importlib.util.spec_from_file_location("_vartrace_sweep_probes", probes.__file__)
    sweep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep)
    sweep._SIZES = {**probes._SIZES, "S": 512}
    sweep._record = _record
    return sweep.evaluate(model, tokenizer, data_dir, out_dir, step, quick)
