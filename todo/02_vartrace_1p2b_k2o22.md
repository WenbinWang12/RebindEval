# 02 — VarTrace 1.2B component arms, block k2-o22

**36 cells, about 31 GPU-hours, roughly 4 hours on eight H100s.**
Prerequisites: `00_BOOTSTRAP.md` passed and task 1 passed its acceptance test. Run this **after**
task 1, using all eight idle GPUs; do not interleave the two task chains.

## Goal

Complete the 1.2B column of Table `tab:vtcomp`. Of its four blocks, k0-o21 and k2-o21 are finished on
OSU, k0-o22 is running there (3 of 36 on 11-27), and **k2-o22 has not started**. This is the last
block of that column.

VarTrace at 1.2B costs 0.85 h a cell against iGSM's 1.82, so this is the cheapest remaining block in
the whole campaign, and it closes out a table column on its own.

## Same preconditions as task 1

Block k2-o22 is at **zero** completed cells, which is what makes it movable. It is registered on the
OSU storage for host class `h200` (`AMENDMENT_E4F_1P2B_20261125.md`), so running it here replaces
that registration and changes `campaign_sha256`.

**Put this block in the same amendment you write for task 1.** It is the same move for the same
reason on the same day; one amendment covering three blocks is clearer than two covering one and two,
and it keeps a single statement of what changed.

## Stop the OSU item first

The chain that owns it is `h200_1p2b_vartrace`, and unlike task 1's chain that one **was running** on
11-27 (its last log line was `vartrace/1.2b/components/k0-o22: driver start`). So:

1. **Leave k0-o22 alone.** It is in flight on h200 with 3 cells done. Do not touch it. This task is
   only k2-o22.
2. Stop the chain shell **after** k0-o22 finishes, or stop it now and accept that k0-o22's remaining
   cells need the chain restarted on an env file holding only k0-o22. Stopping a chain shell while a
   driver is mid-item can write a spurious `.FAILED`; the safe order is: stop the chain shell first,
   let the running cells finish by themselves, then confirm.
3. Record it in the chain log, as in task 1.

If this coordination is awkward, **do task 1 first and revisit**: by the time 72 iGSM cells are done
here, h200 may well have finished k0-o22 by itself, and then k2-o22 is free to take with no
interleaving at all. Check before assuming.

## Register and run

Env file: [`env/h100x_vartrace_1p2b_k2o22.env`](env/h100x_vartrace_1p2b_k2o22.env).

Note the two differences from task 1, both from the existing OSU env files and both required:

- **microbatch 16** (iGSM 1.2B uses 4);
- template `reports/RR_VARTRACE_V1_20261024/1.2b/e1/CAMPAIGN.json`, not the iGSM one.

```bash
R=<project root>
T=$R/scripts/rr_e4f_stage_tools_20261121
ls $R/reports/RR_E4F_20261121/*.FAILED 2>/dev/null   # must print nothing

cd $T && nohup setsid bash $T/e4f_chain.sh $T/h100x_vartrace_1p2b_k2o22.env \
    >> $R/reports/RR_E4F_20261121/chain_h100x_vartrace_1p2b_k2o22.out 2>&1 < /dev/null &
```

The host-class smoke runs once per task and scale, so VarTrace gets its own smoke even though iGSM
already smoked on this host. Let it.

## Acceptance

As task 1, with one addition that matters for this task specifically.

The paper reads VarTrace by **valid derivation**, which is **not** in `COMPLETE.json` — that file
carries only `official` and `answer`. It has to be recomputed with `vt_rescore.score` over the
final-step per-item jsonl, on the machine that holds the runs. Use
`tools/packaging/vt_final_rescore.py` as the reference for the serving-host copy:

```bash
<venv>/bin/python -I vt_final_rescore.py <project root> 1.2b > vt_1p2b_final.json
```

It must report **`"scoring_conflicts": 0`**. A nonzero count means the rescorer and the evaluator
disagree about some item, and the numbers must not be used until that is understood.

This is also why the package must be built with `--limit-mb 400`: the 26 MB default drops the
`final_jsonl` group, and without it the valid-derivation column cannot be computed at all.

## After both tasks

With k2-o22 done, `tab:vtcomp` has four complete blocks at 1.2B and `tab:igsmcomp` has four at 1.2B
(assuming OSU finishes iGSM k2-o21). At that point both tables are complete at every scale except
the 300M fill-in blocks on the A100, and the paper's scale story runs 130M → 1.2B with no dashes in
the component tables.

Report that state when you get there — it is a milestone worth the user knowing about, and it changes
what the appendix text can claim.
