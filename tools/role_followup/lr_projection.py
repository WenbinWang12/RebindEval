"""Project the actual final LR-control updates using one shared base gradient pass."""

import argparse
import fcntl
from pathlib import Path

from . import delta, lr_eval, panel, report, run, sources, spectral_delta
from ..role_gradient_decomp_20261225 import hidden_parameters


ARMS = tuple(
    f"k{rotation}-o23_lr{lr}_p{power}"
    for rotation, lr in [(0, "3e-4"), (2, "3e-4"), (0, "1e-4"), (0, "1e-3")]
    for power in ("0", "0.5", "1")
)


def project(out, arms, step=682, smoke=False):
    import torch
    import transformers

    device = lr_eval.device_fp32()
    if not arms or len(set(arms)) != len(arms) or not set(arms).issubset(ARMS):
        raise ValueError("Need distinct arms from the frozen design")
    if not smoke and step != 682:
        raise ValueError("Formal projection is fixed to step 682")
    data = out / "vt"
    panel.validate(data)
    anchors = list(panel.rows(data / "probe_M.jsonl"))
    delta._validate_anchors(anchors)
    base, receipt = lr_eval.checked_base()
    root = out / ("smoke" if smoke else "arms")
    endpoints = {arm: root / arm / f"step-{step:04d}" for arm in arms}
    prefix = "smoke_projection" if smoke else "projection"
    target = out / f"{prefix}.json.gz"
    progress = out / f"{prefix}.progress.json.gz"
    with (out / f".{prefix}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        digests = {arm: lr_eval.checkpoint_digest(folder, step) for arm, folder in endpoints.items()}
        identity = dict(
            base_receipt=receipt, endpoint_sha256=digests, checkpoint_step=step,
            anchor_sha256=panel.FILES["probe_M.jsonl"],
            code_sha256={Path(path).name: sources.sha(Path(path)) for path in (
                __file__, spectral_delta.__file__, delta.__file__,
            )},
        )
        resume = []
        for path in (target, progress):
            if path.exists():
                old = report.load(path)
                if any(old.get(key) != value for key, value in identity.items()):
                    raise ValueError(f"Incompatible projection checkpoint at {path}")
                if path == target:
                    print(f"{target} already complete", flush=True)
                    return
                resume = old["records"]

        # The earlier runner reserves three labels for its embedded 3-arm summary.
        # Reuse its GPU pass unchanged and restore the LR-control arm labels afterwards.
        # A selected subset with fewer than three can share the first endpoint for
        # the surplus labels. Those aliases are omitted from the saved records.
        slot_names = spectral_delta.SPECTRAL_ARMS[:len(arms)] + tuple(arms[3:])
        slots = dict(zip(slot_names, arms, strict=True))
        padded_slots = dict(slots)
        for alias in spectral_delta.SPECTRAL_ARMS[len(arms):]:
            padded_slots[alias] = arms[0]
        engine_inputs = {alias: endpoints[arm] for alias, arm in padded_slots.items()}

        def restored(records):
            return [
                dict(record, projection={arm: record["projection"][alias] for alias, arm in slots.items()})
                for record in records
            ]

        def save_progress(records):
            report.save(progress, dict(**identity, records=restored(records)))

        engine_resume = [
            dict(record, projection={
                alias: record["projection"][arm] for alias, arm in padded_slots.items()
            }) for record in resume
        ]
        model, tokenizer = run.load_model(base, device)
        hidden = hidden_parameters(model)
        if len(hidden) != 224:
            raise ValueError(f"Expected 224 hidden matrices, found {len(hidden)}")
        with torch.no_grad():
            pieces = [weight.flatten() for _, weight in hidden]
            base_norm = torch.stack([torch.dot(piece, piece) for piece in pieces]).sum(
                dtype=torch.float64
            ).sqrt().item()
        if not base_norm > 0:
            raise ValueError("Empty base hidden weights")
        result = spectral_delta.compute(
            model, tokenizer, anchors, engine_inputs, device,
            resume_records=engine_resume, on_progress=save_progress,
        )
        norms = {arm: result["update_norms"][alias] for alias, arm in slots.items()}
        relative = {arm: norm / base_norm for arm, norm in norms.items()}
        report.save(target, dict(
            **identity, records=restored(result["records"]), update_norms=norms,
            base_norm=base_norm, relative_update_norms=relative, arms=list(arms),
            hidden_matrices=result["hidden_matrices"], components=result["components"],
            direction=result["direction"], n_questions=result["n_questions"],
            n_families=result["n_families"],
            runtime=dict(dtype="float32", attention="eager", tf32=False,
                         torch=str(torch.__version__), transformers=transformers.__version__,
                         gpu=torch.cuda.get_device_name(device)),
        ))
        progress.unlink(missing_ok=True)
        print(f"Projected {len(arms)} actual updates onto {len(anchors)} anchors at {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", action="append", choices=ARMS,
                        help="Explicitly select a completed arm (repeatable). Defaults to all twelve.")
    parser.add_argument("--step", type=int, default=682)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and not args.arm:
        parser.error("--smoke requires explicit --arm")
    project(args.out.resolve(), args.arm or ARMS, args.step, args.smoke)


if __name__ == "__main__":
    main()
