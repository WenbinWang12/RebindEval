# VarTrace next-variable and ordering studies

The first analysis uses saved text. The other four experiments are prospective. The inference jobs and training jobs have independent outputs and can run in either order. A line may be true even when its operands were omitted. The released correctness metric is kept separate from dependency order. Multiple legal topological orders are allowed.

## 1. Archived results

The [VarTrace summary and coverage](../../results/order_followup_20261227/archive/README.md) describes the multi-block endpoints, training-loss crossings, module interventions and reassignment controls. [iGSM](IGSM.md) has its own parser and complete-coverage criterion. From the repository root with NumPy installed, reproduce their estimates from compact counts.

```bash
python tools/order_followup/archive_report.py
python -m tools.order_followup.igsm_archive
```

A separate single-block [endpoint table](../../results/order_followup_20261227/packet/endpoints.csv) uses 43,520 generations from the previous VarTrace endpoint exercise. If the original packet, probe files and displacement projections are available, reparse them with the following command. This step is independent of studies 2–5.

```bash
python -m tools.order_followup.replay --root runs/role_followup_20261227 --out runs/packet_check
```

The accompanying `projection.csv` gives the fraction fitted by the stacked least-squares design. With pooled Gram A, RHS b and n copies of displacement D, it is bᵀA⁻¹b / (n‖D‖²), as a percentage. The two-component fractions for AdamW and Muon span roughly 0.070%–0.594%. The coefficient ratio describes this small fitted component. It gives no direct estimate of the fraction of behavior or of the network's internal computation determined by binding.

## 2. Which variable comes next?

Measure candidate likelihoods at gold line boundaries without selecting on errors. Each continuation includes the full space, name and equals sign. Sum autoregressive token log probabilities, with no length normalization. Compare the reference name to all variables and retain the distinction between other ready choices, premature choices and repeats. A different ready choice can be correct. Shares are normalized over the candidate set only. The panel is built before loading endpoints.

* The four whole-map conditions are seen, rebind, foreign (trained only in other families), and novel (outside the fine-tuning pool). There are 1,456 boundaries per condition.
* The `due_*` variants change only the reference variable throughout the prefix, holding other names fixed. Match continuation and input lengths across the four names. There are 1,447 sets, with nine unmatched boundaries. The remaining differences in token identity or pretraining exposure are potential confounds.
* At 1,320 sites we also change only a competing variable in a rebound problem. The old name used to occupy the due slot. Its control did not. Both names are new to the competing slot. Match the number of training maps containing the name, the token lengths, and the exact competing slot. These counts need not imply equal numbers of training events. Prefer premature competitors. There are 1,207 such pairs, and 136 boundaries without any matched pair.

Primary contrasts in `macro.csv` are the Muon minus AdamW change in `lure_log_odds` (log P(competitor) minus log P(reference)) for `lure_old_early__minus__lure_control_early` and in `early_share` for `due_rebind__minus__due_foreign`. A selective positive lure effect would support old-role interference. A general loss across unfamiliar assignments with little lure effect would also be compatible with weak transfer of the ordering rule. A wide interval around zero cannot establish equivalence. The model's free choices may differ from its behavior on correct prefixes.

## 3. Number and location of reassignments

Evaluate 1,824 free-generation problems. Keep the parent, constants, graph and premise order. Place 0, 1, 2 or 4 familiar names on unseen path slots, 1 or 3 on unseen distractor slots, displace every slot, or use all novel names. The path contains the dependency closure of the query. Off-path conditions have only 160 and 128 eligible parents. Compare paired parents before averaging. The main location contrast is `path1__minus__off1`, at equal counts. Use `path1__minus__path0` through `path4__minus__path0` to describe dose. Sets of affected slots need not be nested. A negative optimizer interaction in valid rate, or a positive one in premature first errors, points to greater Muon sensitivity.

## 4. Fixed and rotating names during training

See [MIXED.md](MIXED.md). This uses eight new one-pass training jobs and matched within-model comparisons. It tests whether a penalty for moving consistently bound names survives controls for task structure, name identity and exposure. It is the only new training here.

## 5. Truncating hidden displacements

Use the 300M and 520M endpoints from both pretraining sources. For each fine-tuned model, SVD each of the 224 hidden changes W_end − W_base. At retained fractions 25% and 50%, keep the leading ceil(fraction × smaller dimension) directions in each matrix. Hold all non-hidden parameters at their fine-tuned values. Compare to both the unaltered endpoint and a full-rank change scaled to the same Frobenius norm separately in each matrix. Rebuild each intervention from the original weights. The primary comparison is `G2_head50__minus__G2_scale50` for validity, alongside its G1 counterpart and the comparison against full. A relative advantage over scaling does not imply absolute recovery. Report M, G1 and G2 even if all deteriorate. This concerns the spectrum of cumulative displacement, which can differ from the spectra of individual steps.

## Running studies 2, 3 and 5

From the repository root use Linux, Python 3.10+, CUDA PyTorch, Transformers, NumPy, tokenizers, safetensors and huggingface_hub. Smoke-tested with PyTorch 2.5.1 and Transformers 4.47.0. Use the pinned models in `tools/role_followup/sources.py`. All endpoints are from the original k0-o21 block at step 682. The archived rates vary. Rank tests require verified base revisions. The 130M endpoints in studies 2 and 3 have unspecified base revisions.

```bash
export OUT="$PWD/runs/order_infer"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python -m unittest discover -s tools/order_followup
python -m tools.order_followup.run prepare --root "$OUT"
# With exactly one allocated GPU visible, smoke-test all three on a few examples.
python -m tools.order_followup.run smoke --root "$OUT" --batch 8
python -m tools.order_followup.run worker --root "$OUT" --batch 16
python -m tools.order_followup.run status --root "$OUT"
python -m tools.order_followup.run report --root "$OUT"
```

Run one worker per available device with a separate single-GPU visibility list, sharing the prepared directory on a filesystem supporting advisory locks. Keep model downloads in a reusable cache. No model credentials belong in logs or committed files. The choice and ladder studies each have 16 tasks (four scales × two pretraining sources × two optimizers). Rank intervention has eight tasks. Each worker skips completed records and tries unclaimed tasks. To retry, invoke the workers on the same root. Choice tasks checkpoint chunks, while rank and ladder restart the unfinished task. Restrict the worker to a subset with `--kinds choice ladder` or `--groups 300m-adamw 300m-muon`. The final report requires all 40 tasks and verifies the frozen protocol. Smoke outputs never count.

Read `paired.csv`, `macro.csv`, `families.csv`, `flow.json` and `complete.json` in the output directory. For any X__minus__Y, compute X minus Y within matched sites, average within parent, then within family. Compare Muon minus AdamW with 20,000 shared family resamples and percentile intervals, seed 20261227. Macro estimates first average the fixed bases within each family. An interval with fewer than two families is unavailable. The `gap` column uses percentage points for events and shares, natural logs for scores and counts for token lengths. `early_false` means that the first false line uses an unwritten variable. `dep` means all produced lines are ready, even in an empty trace. Check valid, exact and answer scores alongside order. These are conditional intervals with no adjustment for multiple comparisons.
