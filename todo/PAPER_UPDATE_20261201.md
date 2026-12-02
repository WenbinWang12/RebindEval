# Paper update — 2026-12-01

What changed in the paper since the 2026-11-30 build (`_collab_20261130c/RebindEval`, 53 pages),
and where every number came from. Measured, not inferred.

## Two experiments finished after the last build

| result | host | finished | what it fills |
|---|---|---|---|
| VarTrace 520M spectral arms, block k2-o22 (6 cells) | OSU h200 | 2026-11-30 19:22 EST | the 520M column of `tab:vtspec` |
| VarTrace 1.2B components, block k2-o22 (36 cells) | h100x | published 2026-11-30 | the third block of the 1.2B column of `tab:vtcomp` |

The iGSM 300M spectral **learning-rate grid** also finished on the A100 at 2026-12-01 11:34 CST
(16/16 cells, spectra 16/16). It enters no table: it selects rates for the main spectral cells,
which are not registered yet, and `tab:vtspec` holds main-experiment cells only.

## `tab:vtcomp`: the 1.2B column now rests on three blocks

The h100x package `E4F_VARTRACE_1P2B_20261130_h100x.zip` (sha256 `1f0074c8…`, 7.4 MB, from the
public dataset `WUrbane/rebindeval-h100x-results-20261128`) carries block k2-o22 complete, 36/36
cells with their per-item outputs.

VarTrace's "valid derivation" is not in `COMPLETE.json`, so the final step was **re-scored** with
the frozen `vt_rescore.score` on the OSU host, against the probe files whose sha256 the packaged
`CAMPAIGN.json` records (`probe_M.jsonl` `e97d1572…`, checked before a single item was scored):

```
cells 36   scoring_conflicts 0
```

Script: `rescore_pkg_vt.py` (this folder), a package-reading variant of
`_e4f_readings/vt_final_rescore.py`. Its output was merged into
`figs/data/e4f_vt_final_20261201.json` (363 + 36 = 399 cells, no key collisions) and
`prep_e4f_vt_components.py` was re-run. Block k0-o22 of this scale is still excluded automatically:
33 of its 36 cells are not complete.

Effect on the 1.2B column (AdamW source / Muon source):

```
none    61.9 / 78.5  ->  63.9 / 77.1
all     50.3 / 48.6  ->  49.4 / 47.9
slope  -12.3 / -26.2 -> -11.3 / -26.4
```

The sign and ordering are unchanged; `all` still lies well below `none` from both sources.

## `tab:vtspec`: the 520M column is no longer dashes

Curves exported with `export_vt520_spectral_curves.py` (this folder; the 300M exporter with the
size changed), read at matched training loss by `make_vt520_spectral.py` — the same rule as 130M
and 300M, Rebind interpolated in log Train-gold-NLL where it first falls through 1e-2.

| arm | AdamW source | Muon source | blocks |
|---|---:|---:|---|
| Muon on all hidden matrices | 13.1 | 17.2 | 4 |
| `p=0` | 12.4 | 18.1 | 2 |
| `p=0.5` | 14.2 | 21.0 | **1** |
| `p=1` | **17.5** | **33.7** | **1** |
| AdamW | 18.6 | 26.5 | 4 |

`p=1` beats Muon-on-all by +4.4 and +16.5 points, and from the Muon source exceeds AdamW
(33.7 against 26.5). This is the 130M and 300M mechanism again at a third scale.

**The 520M `p=0.5` and `p=1` entries rest on one block each**, because block k0-o21's four cells
are the ghost runs described below and k0-o22's are the learning-rate grid. The caption and the
prose both say so; they are read for magnitude, not for a between-block spread.

## Prose and captions corrected to match

- `sec/06_accounts.tex`: 1.2B Muon-source fall 78.5 → 48.6 becomes **77.1 → 47.9**; slope range
  `-10.3` to **`-26.4`**; largest Q/K − V/O difference 5.9 → **4.0** points (recomputed over all
  four scales; 130M is 3.5, the largest is now 1.2B AdamW source at 4.0).
- `sec/01_intro.tex`: "by up to 26.2 points per unit share" → **26.4**.
- `sec/11_appendix.tex`: "two at 1.2B" → **three**; the slope list and the fall list for 1.2B;
  the whole fall 29.9 → **29.2** points; largest equal-share spread 13.3 → **11.4** points;
  both table captions; and the spectral paragraph gained the 520M sentence, so its marker
  narrowed from `[TBD: 520M and 1.2B]` to `[TBD: 1.2B]`.

## A generator fix, needed to run any of this

`figs/make_comp_table.py` wrote to `sec/10_appendix.tex`, which no longer exists — the appendix was
renamed `11_appendix.tex` on 2026-11-29 and the generators were never pointed at it. It now prefers
`11_appendix.tex` and falls back. It also reads and writes with `newline=""`, because the paper
sources are CRLF and Python's text mode was rewriting all 3368 lines of the file on every run.

**The same bug is still in** `make_controls_tables.py`, `make_dw_table.py`, `make_fig_theory.py` and
`make_formats_tables.py` — they all name `sec/10_appendix.tex`. They were not run here and are not
fixed here.

## Build

`latexmk -pdf -g main.tex`, 53 pages, exit 0, no errors, no undefined references, one overfull
hbox (7.95pt, lines 66–71) — the same single box as the 2026-11-30 build, in the same place.

## Not folded in, and why

- **VarTrace 520M spectral block k0-o21** (4 cells: A/`p=0`, M/`p=0`, M/`p=0.5`, M/`p=1`) is the
  ghost run found on 2026-11-30: the h100 driver started 2026-11-29 08:43 and died leaving
  `STATUS.json` at `running`, empty worker logs and no evaluations. Those four cells would give
  `p=0.5` and `p=1` a second block at 520M. Unfixed; the chain is not restarted.
- **iGSM spectral arms above 130M**: the grid is measured but no `E4F_SPECTRAL_LR_DECISION.json`
  exists for iGSM, so no main cell can be registered and no column can be filled.
- **VarTrace 1.2B spectral**: update 2026-12-02 — H100X completed all 16 LR-grid cells and 2 p0 cells. Results and final-step rescoring are published in `analysis/h100x_sync_20261202/`; final LR selection and follow-up blocks remain pending. The earlier “not run anywhere” statement was stale.

---

# Intro and Figure 1 caption revised (2026-12-01, later the same day)

The authors supplied a rewritten introduction and Figure 1 caption with four `[CITE: ...]`
placeholders. The prose is theirs; what follows is what was resolved and what was checked.

## The four placeholders, resolved

| placeholder | resolved to | why |
|---|---|---|
| large models pretrained with Muon | `kimiteam2025k2` (Kimi K2, arXiv 2507.20534, 2025) beside the existing `liu2025muonscalable` | K2 is a 1T-parameter MoE pretrained on 15.5T tokens with MuonClip, a Muon variant; Moonlight is the 3B/16B predecessor. Together they support "a common choice for pretraining". |
| fine-tuning LMs for math or multi-step reasoning | `cobbe2021gsm8k` (arXiv 2110.14168) and `nye2021scratchpads` (arXiv 2112.00114) | Both fine-tune a model to write out the intermediate steps of a multi-step solution, which is what this paper's protocol does. Cobbe is also the origin of GSM8K, the ancestor of iGSM. |
| memorization versus generalization in reasoning benchmarks | `wu2025contamination` (AAAI 2026, arXiv 2507.10532) | Shows directly that benchmark gains attributed to reasoning came from contamination, i.e. that accuracy alone cannot tell the two apart — exactly the claim the sentence makes. |
| difference-in-differences design | `card1994minimum` (AER 84(4):772–793) | The canonical two-group, two-period DiD study. |

All five entries were added to `ref.bib` with their metadata verified against arXiv or the
publisher, and bibtex was re-run; the build has no undefined citations.

## Claims checked against the measured data before accepting the new text

- "stay within 3 points of each other on Seen" — the largest |AdamW − Muon| on Seen over all four
  scales, both sources and all three scorings is **2.64 points** (130M, AdamW source, valid
  derivation). True as written. The previous intro made the narrower claim "at most 0.7 points on
  Train and Seen" **at 1.2B**, which is also true (0.68).
- "At 1.2B Muon solves 49.5% and 47.0% … while AdamW solves 62.3% and 79.6%" — matches
  `vt_scale_numbers.json` and pairs correctly by source (AdamW source 62.3 / 49.5, Muon source
  79.6 / 47.0).
- "by up to 26.4 points per unit share" and the Q/K − V/O figure were already corrected earlier
  today against the three-block 1.2B column.

## Also restored by the authors' draft

`saxe2014exact` for the simplicity bias, and `lake2018generalization` with `kim2020cogs` for
systematic generalization. All three were already in `ref.bib` and cited in Related Work; they
are now cited in the introduction as well.

## Build

53 pages, exit 0, no errors, no undefined references, one overfull hbox — the same single box as
before, unmoved.

**The paper source is not in this repository** (`todo/PROGRESS_20261130.md` says so), so the
revised `sec/01_intro.tex` and `ref.bib` live with the paper tree in `_paper_update_20261201/`,
not here. This file records what changed.

## Five more citations in the introduction (same day, after a count)

The intro cited 24 distinct references; it now cites **30**, and `ref.bib` holds 34. The five
additions each attach to a claim that was previously unsupported, rather than padding a list:

| where | added | what it supports |
|---|---|---|
| Muon's definition | `bernstein2024oldoptimizer`, `large2024modular` | the orthogonalized update *is* steepest descent under the spectral norm — the theory the method rests on, previously cited only in Related Work |
| the memory account | `bietti2023birth` | `wang2025muon` reads weight matrices as associative memories; this is where that view comes from |
| binding | `smolensky1990tensor` | role--filler binding in connectionist systems, the origin of the term the paper borrows |
| systematic generalization | `hupkes2020compositionality` | the taxonomy that defines systematicity as one component of compositional generalization |
| the module account | `ruan2026robust` | a second feature-level comparison of the two optimizers, beside `wang2025muon`'s localization |

Metadata for the four new entries was verified against arXiv, JAIR and the ACM DL
(Smolensky 1990, *Artificial Intelligence* 46(1–2):159–216; Hupkes et al. 2020, *JAIR* 67:757–795;
Bietti et al., NeurIPS 2023; Large et al., arXiv 2405.14813). `bernstein2024oldoptimizer` and
`ruan2026robust` were already in `ref.bib`, cited only in Related Work.

Build unchanged: 53 pages, exit 0, no undefined citations, the same single overfull box.

## Introduction expanded to 50 distinct citations

At the authors' request the introduction now cites **50 distinct references** (from 30), and
`ref.bib` holds 51 entries, every one of which is cited somewhere in the paper. The 20 added here
were each attached to a sentence that already made a claim; none was inserted as a bare list.

| claim in the intro | added |
|---|---|
| Muon as one of the matrix-preconditioned optimizers, and its variants | `gupta2018shampoo`, `vyas2025soap`, `si2025adamuon` |
| hyperparameters of such methods transfer across scale | `yang2022tensorv` |
| AdamW's own origin, beside the decoupled-decay variant | `kingma2015adam` |
| the associative-memory reading of weight matrices | `olsson2022induction`, `allenzhu2024knowledge` |
| fine-tuning a model to write out multi-step solutions | `hendrycks2021math`, `wei2022chain`, `lightman2024lets` |
| fine-tuning changes what a model retains, not only what it learns | `biderman2024lora` |
| a network of this size can fit its training data outright | `zhang2017rethinking` |
| role--filler binding, entity tracking and how fine-tuning sharpens it | `dai2024representational`, `kim2023entity`, `prakash2024finetuning` |
| carrying a learned algorithm outside the training distribution | `zhou2024algorithms` |
| distractor variables cost accuracy on their own | `shi2023distracted` |
| generalization can follow memorization only after long training | `power2022grokking`, `nanda2023progress` |
| synthetic tasks let every condition be checked rather than assumed | `ye2025mistakes` |

Metadata for each new entry was verified against arXiv, PMLR, JAIR, TMLR or the ACM DL before it
was written into `ref.bib`; two entries first written as `@inproceedings` with a `journal` field
were corrected to `@article`.

**Build**: 54 pages, exit 0, **no undefined citations**, one overfull hbox (unchanged). The paper
gained one page, all of it bibliography — the main text still ends on page 8, so the ICML
eight-page limit is unaffected.

---

# Independent statistical check, and what I changed in response (2026-12-01 evening)

A reviewer re-derived every number in the updated tables from the raw records and reported back.
Their arithmetic agrees with mine throughout: VarTrace 1.2B 399 cells with 0 scoring conflicts and
the three-block figures (none 63.9 / 77.1, all 49.4 / 47.9, slopes -11.3 / -26.4, largest
Q/K - V/O 4.0); the 520M spectral means, differences and per-arm block counts; and the iGSM
slopes, endpoints and block spreads. Two real errors were found, and one change was wrong.

## The two errors they found, both accepted

1. **`sec/11_appendix.tex`: "one block at 1.2B" for the iGSM component arms, where the data has
   three.** This was a pre-existing error in the 2026-11-30 source, not something introduced
   today — `e4f_igsm_components.json` has `n_blocks: 3` for both sources at 1.2B, and the
   neighbouring `tab:igsmcomp` caption already said "three at 1.2B". Fixed to three.
2. **`make_vt520_spectral.py`: my docstring was the 300M one.** I derived the 520M script from the
   300M script and left the sentence "Three blocks carry p = 0.5 and p = 1 rather than four",
   which is false at 520M. The corrected text states the real per-arm counts: four for `all` and
   AdamW, two for `p = 0`, one each for `p = 0.5` and `p = 1`, and says why (k0-o21 is the
   archived ghost run, k0-o22 is the learning-rate grid). My error; their wording is right.

The README's stale page count, overfull-box description and build command were also corrected.

## One change that was wrong, and is reverted

The check also **deleted `bagai2026muon` outright** — from `ref.bib`, from the introduction's list
of fine-tuning comparisons, and from the Related Work sentence that read "and \citet{bagai2026muon}
find that Muon matches Adam in fine-tuning loss once the learning rate of its auxiliary AdamW is
tuned, which is why we sweep it". This deletion was not mentioned in the report.

It is restored, for three reasons:

- **The reference is real.** "Does Muon's Pretraining Advantage Over Adam Survive Fine-Tuning?"
  (Bagai, Geiping, Orvieto) is listed on the OPT 2026 (NeurIPS workshop) programme.
- **The claim matched the paper.** That work full-parameter fine-tunes Qwen3-4B sweeping the Muon
  rate, the auxiliary rate, weight decay and batch size, and concludes that once both group
  learning rates are tuned Muon and Adam reach similar validation losses. That is what the deleted
  sentence said.
- **Deleting it broke the argument.** What remained was "We therefore sweep the learning rate of
  Muon's auxiliary AdamW group", with the finding that motivates the sweep removed — a `therefore`
  with no antecedent.

While verifying it I also added `li2026pretrainingscale` ("Pretraining Data Scale Reverses the
Muon--AdamW Fine-Tuning Gap", arXiv 2611.03633), which reports that the sign of the fine-tuning gap
depends on the pretraining data budget. It belongs in the same list and in Related Work.

**The introduction now cites 51 distinct references** and `ref.bib` holds 52, all of them cited.

## A note on the mechanics

Four section files came back converted from CRLF to LF (`10_related.tex`, `11_appendix.tex` and
others). That is the same text-mode rewrite that `make_comp_table.py` was fixed for earlier today.
It is harmless to LaTeX and the repository has no `.gitattributes` rule for `.tex`, so the files
were left as they are rather than converted back and forth, but a generator that writes these files
must keep using `newline=""` or it will reflow whichever convention it finds.

Also, `latexmk` does run here: `perl` is present at `/usr/bin/perl` under Git Bash, and
`latexmk -pdf -g main.tex` completes with exit 0. The report's conclusion was reached from a shell
without Perl on its path; the direct `pdflatex`/`bibtex` route it used is equivalent and both were
re-run for this build.

**Build after the revert**: 54 pages, exit 0, 52 bibliography entries, no undefined citations, one
7.95pt overfull hbox — unchanged.
