"""Run the independent three-arm Spectral displacement experiment."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import delta, panel, report, run, sources, spectral_delta
else:
    import delta
    import panel
    import report
    import run
    import sources
    import spectral_delta


HERE = Path(__file__).resolve().parent
PANEL_SHA = "1673305e3228f891182bed013d9813b343c568742cbb4bf7b6fd6cd0dc17e169"
PROGRESS_NAME = ".progress.json.gz"
EXPERIMENT_GROUPS = tuple(
    group for group, spec in sources.GROUPS.items() if spec["size"] in ("130m", "300m", "520m")
)


def protocol():
    code = [
        HERE / "spectral_run.py",
        HERE / "spectral_delta.py",
        HERE / "delta.py",
        HERE / "sources.py",
        HERE / "panel.py",
        HERE / "run.py",
        HERE.parent / "role_gradient_decomp_20261225.py",
        panel.VT / "vt_generate.py",
        panel.VT / "vt_task.py",
        sources.BASES,
    ]
    payload = {
        "code": {path.relative_to(HERE.parent).as_posix(): sources.sha(path) for path in code},
        "panel_sha256": PANEL_SHA,
        "panel_files": panel.FILES,
        "tokenizer_sha256": panel.TOKENIZER,
        "revisions": sources.REVISIONS,
        "spectral_arms": list(spectral_delta.SPECTRAL_ARMS),
        "groups": list(EXPERIMENT_GROUPS),
        "powers": {"spectral_p0": 0.0, "spectral_p05": 0.5, "spectral_p1": 1.0},
        "settings": {
            "experiment": "VarTrace E4F",
            "block": "k0-o21",
            "rotation": 0,
            "order_seed": 20261021,
            "step": 682,
            "spectral_anneal_steps": 0,
            "probe": "M",
            "questions": 256,
            "families": 16,
            "questions_per_family": 16,
            "hidden_matrices": 224,
            "dtype": "float32",
            "attention": "eager",
            "tf32": False,
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["protocol_sha256"] = hashlib.sha256(encoded).hexdigest()
    return payload


def prepare(root):
    from tokenizers import Tokenizer

    root.mkdir(parents=True, exist_ok=True)
    data = root / "vt"
    if not data.exists():
        subprocess.run(
            [sys.executable, str(panel.VT / "vt_generate.py"), "--out", str(data)],
            check=True,
        )
    panel.validate(data)

    tokenizer_path = sources.download("130m-adamw", "none", "tokenizer.json")
    if sources.sha(tokenizer_path) != panel.TOKENIZER:
        raise ValueError("Unexpected tokenizer hash for the frozen panel")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    sample = panel.build(
        data,
        lambda text: tokenizer.encode(text, add_special_tokens=False).ids,
    )
    if sample["sha256"] != PANEL_SHA:
        raise ValueError("Generated M anchors differ from the frozen panel")

    report.save(root / "panel.json.gz", sample)
    frozen = protocol()
    config_path = root / "protocol.json"
    if config_path.exists() and report.load(config_path) != frozen:
        raise ValueError("Different code or settings in the existing result directory")
    report.save(config_path, frozen)
    print(sample["flow"], flush=True)


def _load_frozen(root):
    panel.validate(root / "vt")
    frozen = report.load(root / "protocol.json")
    sample = report.load(root / "panel.json.gz")
    if (
        frozen != protocol()
        or sample["sha256"] != PANEL_SHA
        or panel.vt_task.digest(sample["pairs"]) != PANEL_SHA
    ):
        raise ValueError("Inconsistent code, panel or protocol")
    return frozen, sample


def _arms_for_group(group):
    arms = list(spectral_delta.SPECTRAL_ARMS)
    if group == "300m-adamw":
        arms.extend(spectral_delta.VALIDATION_ARMS)
    return arms


def worker(root, group):
    import torch
    import transformers

    frozen, _ = _load_frozen(root)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Each worker must see exactly one allocated CUDA device")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")

    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (root / "locks").mkdir(parents=True, exist_ok=True)
    result_path = raw_dir / f"{group}.json.gz"
    progress_path = raw_dir / f"{group}{PROGRESS_NAME}"
    with (root / "locks" / f"{group}.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if result_path.exists():
            existing = report.load(result_path)
            if existing.get("protocol") != frozen["protocol_sha256"] or existing.get("group") != group:
                raise ValueError(f"Incompatible completed result {result_path}")
            print("Resuming, group already complete", group, flush=True)
            return

        folders = {}
        receipts = {}
        for arm in ["base", *_arms_for_group(group)]:
            folder, receipt = sources.stage(group, arm)
            folders[arm] = folder
            receipts[arm] = receipt
            print(f"Verified {group}/{arm}", flush=True)

        progress_records = []
        if progress_path.exists():
            progress = report.load(progress_path)
            if (
                progress.get("protocol") != frozen["protocol_sha256"]
                or progress.get("group") != group
                or progress.get("checkpoint_receipts") != receipts
            ):
                raise ValueError(f"Incompatible progress file {progress_path}")
            progress_records = progress["records"]
            print(f"Resuming {group} at anchor {len(progress_records)}/256", flush=True)

        model, tokenizer = run.load_model(folders["base"], device)
        common = {
            "protocol": frozen["protocol_sha256"],
            "group": group,
            "checkpoint_receipts": receipts,
        }

        def save_progress(records):
            report.save(progress_path, dict(**common, records=records))

        try:
            result = spectral_delta.compute(
                model,
                tokenizer,
                panel.rows(root / "vt" / "probe_M.jsonl"),
                {arm: folders[arm] for arm in _arms_for_group(group)},
                device,
                resume_records=progress_records,
                on_progress=save_progress,
            )
        finally:
            del model, tokenizer
            torch.cuda.empty_cache()

        output = dict(
            **common,
            runtime={
                "torch": str(torch.__version__),
                "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(0),
            },
            base_revision_known=sources.GROUPS[group]["size"] != "130m",
            **result,
        )

        if group == "300m-adamw":
            legacy_records = [
                {
                    "family_id": record["family_id"],
                    "gram": record["gram"],
                    "projection": {
                        arm: record["projection"][arm]
                        for arm in spectral_delta.VALIDATION_ARMS
                    },
                }
                for record in result["records"]
            ]
            legacy_fits = delta.summarize(legacy_records)
            validation = {
                "two_component_delta_kappa": legacy_fits["two_component"]["delta_kappa"],
                "three_component_delta_kappa": legacy_fits[
                    "three_component_with_noise"
                ]["delta_kappa"],
                "expected_two_component": 0.00582939,
                "expected_three_component": 0.00582866,
                "tolerance": 0.0001,
                "passed": (
                    abs(legacy_fits["two_component"]["delta_kappa"] - 0.00582939) <= 0.0001
                    and abs(
                        legacy_fits["three_component_with_noise"]["delta_kappa"]
                        - 0.00582866
                    )
                    <= 0.0001
                ),
            }
            output["legacy_two_arm_validation"] = validation

        report.save(result_path, output)
        if progress_path.exists():
            progress_path.unlink()
        print(f"Finished {group}", flush=True)

        if group == "300m-adamw" and not output["legacy_two_arm_validation"]["passed"]:
            raise RuntimeError(
                "300m-adamw two-arm acceptance failed. Inspect its saved raw result before continuing."
            )


def launch(root, gpus):
    import torch

    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("Pass distinct currently available GPU indices")
    if any(index < 0 or index >= torch.cuda.device_count() for index in gpus):
        raise ValueError("GPU index is not visible to this process")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible is not None else [
        str(index) for index in range(torch.cuda.device_count())
    ]
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    groups = list(EXPERIMENT_GROUPS)

    def lane(lane_index):
        failures = []
        for group in groups[lane_index::len(gpus)]:
            physical_index = devices[gpus[lane_index]]
            environment = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=physical_index,
                TOKENIZERS_PARALLELISM="false",
            )
            print(f"GPU {physical_index} -> {group}", flush=True)
            with (logs / f"{group}.log").open("a", encoding="utf-8") as log:
                process = subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(HERE / "spectral_run.py"),
                        "worker",
                        "--root",
                        str(root),
                        "--group",
                        group,
                    ],
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if process.returncode:
                failures.append(group)
        return failures

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        failures = [group for group_list in pool.map(lane, range(len(gpus))) for group in group_list]
    if failures:
        raise RuntimeError(f"Inspect independent group logs for failures: {failures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "worker", "run"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", type=int)
    parser.add_argument("--group", choices=EXPERIMENT_GROUPS)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        with (root / "prepare.lock").open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prepare(root)
        return
    if args.action == "worker":
        if not args.group:
            parser.error("worker requires --group")
        worker(root, args.group)
        return
    if not args.gpus:
        parser.error("run requires --gpus")
    with (root / "launch.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (root / "protocol.json").exists():
            prepare(root)
        _load_frozen(root)
        launch(root, args.gpus)


if __name__ == "__main__":
    main()
