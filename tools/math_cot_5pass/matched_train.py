"""Replay the unchanged 500-step main trajectory for fit and FLOPs comparisons."""
import json
import math
import time

if __package__:
    from . import train
    from .compute_budget import cumulative
    from .matched_plan import (ANCHORS, ARMS, MICRO, RATES, REVISION, SEED, TARGETS,
                               cost_bracket, fit_bracket, source_hashes)
else:
    import train
    from compute_budget import cumulative
    from matched_plan import (ANCHORS, ARMS, MICRO, RATES, REVISION, SEED, TARGETS,
                              cost_bracket, fit_bracket, source_hashes)


def replay(args, cfg, model, tokenizer, panels, main, opts, trainer):
    start = time.monotonic()
    out = args.out_dir
    sources = source_hashes()
    if (cfg["revision"] != REVISION or cfg["main_steps"] != ANCHORS[-1]
            or any(sources[k] != v for k, v in cfg["code_sha256"].items())):
        raise RuntimeError("Model, schedule or optimizer source mismatch")
    protocol = out.parent.parent / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_bytes())["code"] != sources:
        raise RuntimeError("Replay source differs from the frozen protocol")
    cfg["code_sha256"] = sources
    trainer.save(out / "config.json", cfg)
    layout = json.loads((args.model / "config.json").read_bytes())
    layout["partition"] = cfg["partition"]
    curves = {arm: cumulative(layout, main, arm, MICRO) for arm in ARMS}
    costs = curves[args.optimizer]
    caps = [curves["adamw"][i] for i in ANCHORS]
    brackets = [cost_bracket(costs, cap) for cap in caps]
    required = set(ANCHORS)
    for lo, hi, _ in brackets:
        required.update((lo, hi))
    trainer.save(out / "budget.json", dict(cumulative=curves, anchors=ANCHORS, caps=caps,
                                          brackets=brackets, planned_test_steps=sorted(required)))
    print("Planned budget and same-step tests", sorted(required), flush=True)
    probes, hits, tested = {}, {}, set()

    def measure(step, split):
        tag = f"main_{step:04d}_{split}"
        rows = panels[split]
        # evaluate restores train/eval mode, RNG state and precision.
        result = train.evaluation.evaluate(model, tokenizer, rows, out, tag,
                                            generate=split == "test", batch_size=args.eval_batch_size,
                                            max_new_tokens=512)
        if result["n"] != len(rows) or not 0 <= result["nll"] < math.inf:
            raise RuntimeError(f"Incomplete evaluation {tag}")
        if split == "test":
            if not 0 <= result["accuracy"] <= 1:
                raise RuntimeError(f"Invalid accuracy {tag}")
            tested.add(step)
        print(tag, json.dumps(result, allow_nan=False), flush=True)
        return result["nll"]

    previous = None
    with (out / "metrics.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        for step in range(ANCHORS[-1] + 1):
            if step:
                batch = main[(step - 1) * train.BATCH:step * train.BATCH]
                entry = train.update(trainer.loss_for, model, opts, batch, step, args.lr,
                                     tokenizer.eos_token_id, MICRO)
                if entry["microbatch"] != MICRO:
                    raise RuntimeError("Microbatch change invalidates precomputed FLOPs")
                entry.update(branch="main", seconds=time.monotonic() - start, flops=costs[step])
                record = json.dumps(entry, allow_nan=False)
                print(record, file=log)
                if step <= 3 or step % 5 == 0:
                    print(record, flush=True)
            if step % 10 == 0:
                probes[step] = measure(step, "train")
                for target in TARGETS:
                    if target in hits:
                        continue
                    bracket = fit_bracket(probes, target)
                    if bracket is not None:
                        hits[target] = bracket
                        required.update(bracket[:2])
                        print("NLL crossing", target, bracket, flush=True)

                # Only weights are needed to score an earlier checkpoint. Keep optimizer
                # state live and copy into the existing Parameters, preserving their identity.
                need_left = step - 10 in required - tested
                keep = len(hits) < len(TARGETS) and step < ANCHORS[-1] and step not in required
                current = train.cpu_copy(model.state_dict()) if need_left or keep else None
                if need_left:
                    if previous is None:
                        raise RuntimeError(f"Missing left endpoint before step {step}")
                    try:
                        model.load_state_dict(previous, strict=True)
                        measure(step - 10, "test")
                    finally:
                        model.load_state_dict(current, strict=True)
                previous = current if keep else None
                del current
            if step in required and step not in tested:
                measure(step, "test")
    if tested != required:
        raise RuntimeError("Incomplete test endpoints")
    trainer.save(out / "COMPLETE.json", dict(mode=args.mode, smoke=False, optimizer=args.optimizer,
                                             lr=args.lr, first=args.first, seed=args.seed, steps=step,
                                             crossings=hits, tested=sorted(tested),
                                             seconds=time.monotonic() - start))
    print("Complete", out, flush=True)


if __name__ == "__main__":
    args = train.parse_args(("matched",), __doc__)
    if (args.smoke or args.lr != RATES[args.optimizer] or args.microbatch != MICRO
            or args.seed != SEED + train.GROUPS.index(args.first) or args.eval_batch_size != 64):
        raise ValueError("The matched replay requires fixed settings")
    train.run(args, followup=replay)
