# External benchmarks: status, and why the panel was redesigned (2026-12-02)

Campaign `DESIGN_EXTBENCH_20261201.json`, run on the A100 GPUs 4-7. Inference only; no registered
campaign is touched. Results under `reports/RR_EXTBENCH_20261201/` on that host.

## Panel 1 (the Wen et al. benchmarks, plus sciq and commonsense_qa): COMPLETE, 36 of 36

```
8 pretrained sources        8/8     OptimizerStudy/{adamw,muon}_{130m,300m,520m,1.2b}_4
16 VarTrace 2x2            16/16    vartrace-multipass-*, pretrain-X_finetune-Y_passes-1
12 iGSM 2x2                12/12    igsm-finetune-*, the last two completed 2026-12-02 17:40
```

Two cells took a second attempt. Both 1.2B pretrained sources failed on 2026-12-01 with
`ValueError: Converting from Tiktoken failed`, which transformers raises when `tokenizer.json` is
absent. It is not absent from the repo: the file list of `adamw_1.2b_4` matches `adamw_520m_4`,
which evaluated fine, and the two `tokenizer.json` files are the same 17,209,920 bytes. The cache
was left incomplete by the same 429 window that cost the two iGSM 1.2B cells their `config.json`.
Re-fetched with a serial `snapshot_download` and evaluated from a local path
(`todo/runtime/retry_pre_1p2b.sh`); both completed on 2026-12-02 at 18:10 and 18:20.

The reading of the completed panel is in `EXTBENCH_PANEL1_READING_20261202.md`. In short: the
VarTrace arm shows **no general-ability difference between the optimizers** (mean -0.16 points over
88 differences, 41 of 84 non-tied differences negative (four exact ties), which is what the paper's account predicts; the iGSM arm's
apparent difference is confounded with fine-tuning learning rate and cannot be read as an
optimizer effect.

**The harness was calibrated before anything new was claimed.** Our eight pretrained sources are
the checkpoints of Wen et al. (the `_4` suffix is 4x Chinchilla and the token counts match), so
their appendix tables give published values for six of them. At 130M all ten benchmarks land
within 3 points (largest deviation 0.021 AdamW, 0.030 Muon). That is what licensed the rest.

That calibration also produced a result worth keeping: **at 130M the Muon-minus-AdamW gap on these
benchmarks is not resolvable at all.** Nine of the ten differences lie inside their own 95%
interval, in our run and in theirs; only LAMBADA (+0.034, interval ±0.019) is resolved, and it
agrees in sign with Wen et al. (+0.021).

### The headline reading, VarTrace (16 cells, 88 live-task differences)

Muon-fine-tuned minus AdamW-fine-tuned **from the same source**, which is the external analogue of
the paper's rebinding interaction:

```
16 of 88 differences exceed their own 95% interval (18%); four differences are exact ties
and are excluded from the sign test (41 negative of 84 non-tied, z = -0.22).
Per-task means over the 8 cells, all 11 live tasks, are within +/-2.6 points:
  lambada +1.11  sciq -0.70  piqa -0.58  arc_easy -2.61  hellaswag -0.26
  openbookqa -0.50  wsc273 -1.10  winogrande -0.00  boolq +0.78  arc_challenge +0.68
  copa +1.37
```

No systematic deficit. This is what the paper's account predicts: the rebinding deficit is specific
to re-reading operands through new bindings, not a loss of general ability. Against it, the same
models differ by 13 to 33 points on VarTrace Rebind at 1.2B.

Fine-tuning versus each model's own pretrained source, averaged over the four cells per scale
(points; all 11 live tasks):

```
scale  lambada sciq  piqa  arc_easy hellaswag openbook wsc273 winogrande boolq arc_challenge copa  mean
130m     +6.3  +4.3  -2.1    -1.8      -1.0     -1.5    -0.5     +0.1    -11.1    +0.5  -1.0  -0.7
300m     +5.6  +2.1  -1.7    -6.9      -2.7     -2.1    +0.1     +0.1     +0.9    -0.1  +2.2  -0.2
520m     +4.6  +1.3  -1.3    -5.2      -1.8     -0.5    -1.6     +0.0     +1.5    -1.8  -1.3  -0.5
1.2b     +5.8  -0.7  -1.0    -4.1      -2.2     -0.1    -2.0     -0.3     +4.2    -1.9  +1.7  -0.1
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
| procedure, no knowledge | `arithmetic_2ds`, `arithmetic_3da` | no world knowledge; and VarTrace is itself modular arithmetic, so transfer of the learned procedure is directly readable |

Binding (`wsc273`, `winogrande`) is already in panel 1 and is not repeated.

### Two task-availability findings, both verified before the run started

- **`logiqa` is dropped.** Its loader fetches `raw.githubusercontent.com`, which this host cannot
  reach, and every logiqa repo on the Hub (`EleutherAI/logiqa`, `lucasmccabe/logiqa`,
  `baber/logiqa2`) is a script dataset with the same hardcoded source. The panel therefore has no
  verbal-reasoning column; `arithmetic_2ds/3da` carry the procedure axis alone.
- **`arithmetic_2ds/3da` run from local copies.** `EleutherAI/arithmetic` is also a script dataset,
  and its loader hardcodes `https://huggingface.co/datasets/.../data`, bypassing `HF_ENDPOINT`
  entirely. The JSONL files themselves download fine through `hf_hub_download` on the mirror, so
  `todo/runtime/fix_arithmetic_tasks.py` fetches them and writes task YAMLs that read them from
  disk, with `doc_to_text`/`doc_to_target`/`metric_list` copied from the packaged
  `arithmetic_1dc.yaml` -- same documents, same scoring, no script execution.
  The tasks carry a `_local` suffix because **`--include_path` does not override a built-in task of
  the same name**: a first attempt with the plain names silently loaded the packaged YAML and hung
  on `EleutherAI___arithmetic/.../builder.lock`.

A 130M smoke test scores 0.000 on both arithmetic tasks, which is the model, not the wiring: the
YAML is scoring-identical to the packaged one. Whether these columns discriminate at 1.2B is a
question the run itself answers; if they floor everywhere they join `commonsense_qa` as a dropped
column.

Panel 2 runs behind the iGSM batch rather than beside it (`todo/runtime/panel2_chain.sh` waits for
the retry to release its GPUs, then starts `run_panel2_v2.sh` on all four). Downloads are
serialized behind one flock while the four GPUs evaluate: four parallel downloads rate-limited
hf-mirror with HTTP 429 earlier in the run, which is what cost five cells a retry.

The three QA tasks are `generate_until`, not loglikelihood, and TriviaQA alone has 17,944
validation documents, so they are capped at **2,000 documents per model**. At the accuracy these
models reach (a few percent) that is a standard error of about 0.4 points, far finer than any
difference this panel could resolve. The cap applies to the QA pass only; wikitext and the two arithmetic tasks are scored in full.
`logiqa` is unavailable on this host and is not part of Panel 2.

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


