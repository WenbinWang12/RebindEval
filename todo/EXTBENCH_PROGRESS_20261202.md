# External benchmarks: status, and why the panel was redesigned (2026-12-02)

Campaign `DESIGN_EXTBENCH_20261201.json`, run on the A100 GPUs 4-7. Inference only; no registered
campaign is touched. Results under `reports/RR_EXTBENCH_20261201/` on that host.

## Panel 1 (the Wen et al. benchmarks, plus sciq and commonsense_qa): 34 of 36 models

```
8 pretrained sources        8/8     OptimizerStudy/{adamw,muon}_{130m,300m,520m,1.2b}_4
16 VarTrace 2x2            16/16    vartrace-multipass-*, pretrain-X_finetune-Y_passes-1
12 iGSM 2x2                10/12    igsm-finetune-*, the two 1.2B Muon-source cells retrying
```

**The harness was calibrated before anything new was claimed.** Our eight pretrained sources are
the checkpoints of Wen et al. (the `_4` suffix is 4x Chinchilla and the token counts match), so
their appendix tables give published values for six of them. At 130M all ten benchmarks land
within 3 points (largest deviation 0.021 AdamW, 0.030 Muon). That is what licensed the rest.

That calibration also produced a result worth keeping: **at 130M the Muon-minus-AdamW gap on these
benchmarks is not resolvable at all.** Nine of the ten differences lie inside their own 95%
interval, in our run and in theirs; only LAMBADA (+0.034, interval ±0.019) is resolved, and it
agrees in sign with Wen et al. (+0.021).

### The headline reading, VarTrace (16 cells, 96 differences)

Muon-fine-tuned minus AdamW-fine-tuned **from the same source**, which is the external analogue of
the paper's rebinding interaction:

```
15 of 96 differences exceed their own 95% interval (16%)
per-task means over the 8 cells, all within +/-2.6 points:
  lambada +1.11  sciq -0.70  piqa -0.58  arc_easy -2.61  hellaswag -0.26
  openbookqa -0.50  wsc273 -1.10  winogrande -0.00  boolq +0.78  arc_challenge +0.68
```

No systematic deficit. This is what the paper's account predicts: the rebinding deficit is specific
to re-reading operands through new bindings, not a loss of general ability. Against it, the same
models differ by 13 to 33 points on VarTrace Rebind at 1.2B.

Fine-tuning versus each model's own pretrained source, averaged over the four cells per scale:

```
130m  lambada +6.3  sciq +4.3  arc_easy -1.8  boolq -11.1
300m  lambada +5.6  sciq +2.1  arc_easy -6.9  boolq  +0.9
520m  lambada +4.6  sciq +1.3  arc_easy -5.2  boolq  +1.5
```

LAMBADA and SciQ rise at every scale; ARC-Easy is the one consistent cost. The 130M BoolQ collapse
appears at that scale only and is likelier a format effect than a loss of ability.

## Why panel 1 cannot answer the question that was asked

The user asked for memory and reasoning measured **separately**. Panel 1 does not do that, and the
data says so. Across the 22 models then available, the twelve tasks correlate **0.69 on average,
with 50 of 66 pairs above 0.70** (lambada-sciq 0.97, piqa-openbookqa 0.98,
winogrande-arc_challenge 0.98). One dominant factor - general ability, tracking scale - explains
almost all of it. CommonsenseQA anticorrelates only because it sits at chance (0.18-0.21)
everywhere, which is noise, not a second dimension.

Two tasks named in the design, `triviaqa` and `wikitext`, were **left out of the runner by
mistake** when panel 1 was written. They are the two that most directly carry the memory axis.

## Panel 2: one load per task, all 36 models (queued)

| axis | tasks | why this is single-load |
|---|---|---|
| parametric memory | `triviaqa`, `nq_open`, `webqs` | closed-book recall of facts held in the weights; no reasoning step |
| language modelling | `wikitext` | continuous, so it cannot floor at a multiple-choice chance level |
| procedure, no knowledge | `arithmetic_2ds`, `arithmetic_3da`, `logiqa` | no world knowledge; and VarTrace is itself modular arithmetic, so transfer of the learned procedure is directly readable |

Binding (`wsc273`, `winogrande`) is already in panel 1 and is not repeated.

Panel 2 runs behind the iGSM batch rather than beside it (`todo/runtime/panel2_chain.sh` waits for
the retry to release its GPUs, then starts `run_panel2_v2.sh` on all four). Downloads are
serialized behind one flock while the four GPUs evaluate: four parallel downloads rate-limited
hf-mirror with HTTP 429 earlier in the run, which is what cost five cells a retry.

The three QA tasks are `generate_until`, not loglikelihood, and TriviaQA alone has 17,944
validation documents, so they are capped at **2,000 documents per model**. At the accuracy these
models reach (a few percent) that is a standard error of about 0.4 points, far finer than any
difference this panel could resolve. The cap applies to the QA pass only; wikitext, the two
arithmetic tasks and logiqa are scored in full.

## Environment notes that cost real time

- `lm_eval` must not be installed into the project venv. It pulls `datasets` and can upgrade
  `transformers` 4.46.3, on which every registered evaluator depends.
- `--system-site-packages` inherits the **system** python, not the parent venv, so torch stayed
  invisible and pip began fetching torch 2.15 with the CUDA 13 toolchain. A `.pth` pointing at the
  project's site-packages, plus `--no-deps` on the heavy package, is the working recipe.
- Version floor: `lm_eval` 0.4.4 (0.4.5+ needs transformers >= 5 for `AutoModelForVision2Seq`),
  `accelerate` 1.1.1, `datasets` 2.21 (5.x dropped script-based datasets such as PIQA).
- `subfolder=` in lm_eval 0.4.4 becomes `revision="main/<subfolder>"` - its own code calls this a
  hack - and the Hub rejects it. Subfolder models must be snapshot-downloaded and evaluated from a
  local path.

Nothing from this campaign is in the paper. The user asked for data first.
