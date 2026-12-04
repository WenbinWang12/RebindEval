# H100X assignment — 2026-12-05

This is the explicit GPU assignment `H100X_PROGRESS_20261205.md` says was missing. It was written
after reading `origin/main` through `72942ee`, the A100 live at 04:29–04:45 CST on 2026-12-05, and
every progress file in this folder. The OSU hosts did not answer on port 22 while it was written
(VPN down on the operator's side), so every statement about OSU below is from the record of the
last contact, about 03:45 CST the same day, and is marked as such.

**Authority.** The operator (registrant) gave two instructions on 2026-12-05:

> 现在H100X有八张H100可以使用，可以尽可能把任务都安排下去尽快跑出所有需要的实验结果
>
> 优先分配H100X，然后A100和OSU的

They waive the `host_class` bindings of the designs named below for the work assigned here, and
nothing else: data, learning rates, blocks, evaluation steps, selection rules and gates are
unchanged. Each task still needs its own dated amendment on H100X before its first formal run.

A third standing instruction from the same day applies to everything uploaded: **every Hugging Face
upload goes to a public repository.** Private storage is full; the A100's archiver died on it
(HTTP 403 at 2026-12-04 15:40 UTC). The existing public dataset
`WUrbane/rebindeval-h100x-results-20261128` is the right destination for H100X.

---

## 0. First, a correction: the 48 coverage cells were already run and read on OSU

`AMENDMENT_H100X_OSU_HANDOFF_20261205.md` registers all 48 coverage cells (130M, worlds 3–5, both
sources) on H100X because the operator said "OSU尚未启动任何实验", and calls the repository's OSU
completion claims contradictory. They are not contradictory; they are measured:

| source | cells | read | I_P (primary) | verdict |
|---|---|---|---|---|
| A | 24/24 | 2026-12-03 | −0.08 [−0.17, +0.02] | no predictability effect |
| M | 24/24 | 2026-12-03 18:17 UTC | −0.09 [−0.21, +0.02] | no predictability effect |

Source A is in commit `e421af7` and `VT3W_COVERAGE_READING_20261203.md`. Source M was merged by the
gated script at a clean 24/24 and is in `PROGRESS_20261204.md` (committed with this file); the
result files were pulled off the OSU H100 on 2026-12-04:
`VT3_RESULTS_M_6worlds.md` sha256 `16f472a82f360aea0273049300701526322672a9a8bbf1196dffcd11a5157593`,
`CAMPAIGN_merged_view_M.json` sha256 `83fce97b7a82c44b1a5021c9090e734308e1ef163af003c4e091e74e76b5a986`.
That file was written on 12-04 and not pushed until now, which is why H100X could not see it. The
omission is on this side.

What the operator's sentence most plausibly describes is the **E1X4 4-scale queue** registered on
the OSU H200 on 2026-12-05 (task H4 below): twelve campaigns frozen, one smoke passed, no main cell
started because every permitted card was held by other jobs. That reading is an inference from the
record, not something the operator has confirmed.

What to do with the 48 cells now running on H100X:

- **Let them finish.** At roughly eight minutes a cell they cost under an hour of the eight cards,
  and stopping leaves a partial tranche that is worth less than a whole one.
- **The OSU execution is the authoritative one** for every world/source/regime/optimizer: it ran
  first and its reading is already reported. This is the "authoritative deduplicated source
  selection" your amendment asks for.
- **Package the H100X cells as a same-cell replication across hosts**, never as blocks 7–12. With
  training not bit-reproducible on this stack, 48 paired replicates of registered cells are a direct
  measurement of run-to-run scatter on this task, which the paper currently has only for iGSM. Do not
  merge them with worlds 0–2 into a six-world reading.

---

## The queue, in priority order

| # | task | cells | inputs | state |
|---|---|---:|---|---|
| H1 | iGSM spectral arms, 300M | 36–48 | on H100X (300M closure of 11-28) | **start now** |
| H2 | VarTrace harder variant (VT3H), 1.2B | 48 | `todo/vt3h/harder_runtime_bundle/`, this commit | **start now** |
| H3 | iGSM spectral arms, 1.2B | 36–48 | on H100X (its own 1.2B campaigns) | after H1's grid has exercised the runner |
| H4 | E1X4 4-scale, AdamW/Muon at 2× and 4× | up to 48 | **not delivered yet** — on OSU | wait for the handoff note |
| H5 | iGSM spectral arms, 520M | 36–48 | `todo/igsm520m_delta_20261205/` (delivered 12-05, a delta against the 300M closure) | after H1's grid, in the order shown |
| H6 | E1X4 spectral arms at 4× | 24 | follows H4 and each scale's decision | last |

H1 and H2 are independent and can share the eight cards through the existing per-GPU locks. H1 goes
first because it is short and its decision file gates two later tranches; H2 is the largest block of
work that is ready today. How the two interleave is your call.

Rough cost, from the measured 1.86 h/cell at 1.2B on this host and scaled by parameter count below
that (soft figures): H1 ≈ 25 GPU-h, H2 ≈ 90, H3 ≈ 80, H4 ≈ 135, H5 ≈ 40, H6 ≈ 90. About 460 GPU-h,
a little under two and a half days of eight cards if nothing waits on an input.

---

## H1 — iGSM spectral arms at 300M

**Why.** `tab:vtspec` has no iGSM entry above 130M, and the E1X4 spectral arms (H6) cannot be
registered at a scale until that scale's iGSM decision exists.

**What exists and why it cannot be used.** The A100 ran this grid on 2026-12-01
(`igsm/300m/spectral_lr/k0-o22`, 16/16 cells, 16/16 spectra). It was registered with
`probes: ['M', 'G1', 'G2']` and no `S/` results, so `e4f_select_spectral_lr.py --task igsm` has
nothing to select on, and its final weights were deleted after the spectra were taken. No decision
can be derived from it. It stays in the record as it is.

**What to run.** `DESIGN_E4F.json` `spectral_arms`, unchanged:

1. the learning-rate grid on block k0-o22 — 2 sources × (`p=0.5`, `p=1`) × the source's Muon rate ×
   {1/10, 1/3, 1, 3} = 16 cells — **with the S panel scored**, which is what your
   `igsm_spectral_h100x.py` S lanes do;
2. selection by the derived selector (mean of `namex` and `bothx` on S at step 682; eligible at final
   G1 family-macro ≥ 90% over all families; ties to the smaller rate; an edge adds one half-decade;
   at most three extension rounds; no eligible point means unresolved and that arm is not run
   elsewhere);
3. `p=0` on k0-o22 (2 cells), then `p=0`, `p=0.5`, `p=1` on k0-o21, k2-o21 and k2-o22 (18 cells).

`prepare_e4f_campaign.py` asserts block k0-o22 for `--stage spectral_lr` and requires `--decision`
for every other block under `--stage spectral`, **including `p=0`**. Neither assertion changes.

**Two disclosures your amendment should carry.**

- The 300M component blocks ran on the A100. The spectral arms of those blocks now run on `h100x`,
  so the spectral-versus-component contrast at 300M crosses host classes. The operator has waived
  this; it is the same situation as the VarTrace 1.2B spectral blocks k0-o21 and k2-o21 you already
  ran against OSU's component cells.
- For the k0-o22 `p=0.5` and `p=1` cells there will be two executions, the A100's 12-01 grid cell at
  the selected rate and yours. **Yours is authoritative**, because it is the one the selector read.
  The A100 cell is a replication and is not averaged in.

**Prerequisites your own runner names.** `IGSM_SPECTRAL_H100X.md` says the original A100
`DATA_AUDIT.json` and `STOP_EQUIV_*.json` gate evidence was missing when it was written, and that the
300M template must freeze its selection panel
(`data/rr_surface_v4_E1s_selection/probe_S.jsonl`, sha256
`496a6cbc57c47051dabf549357634ae9d5e5b0eca88070bc0c5c86bd3cee6048`). If the read-only preflight still
refuses on any input, publish the refusal with the file's name and expected hash. The A100 is
reachable from this side and holds `data/rr_surface_v4_E1s`, `data/rr_surface_v4_E1s_selection`,
`scripts/rr_surface_v5_scale_20261024`, `scripts/rr_e4f_igsm_20261121`,
`scripts/rr_e4f_stage_tools_20261121` and all eight base models, so a named request is answered
from there. The 300M base models are the public `OptimizerStudy/{adamw,muon}_300m_4` repositories at
the revisions in `todo/vt3h/harder_runtime_bundle/manifests/EXPECTED_SOURCES_300m.json`.

**Done when.** A final decision (or a recorded `unresolved`) for all four cases; every registered
cell with its ten evaluation steps and its dW spectrum; a result package under 30 MB on the public
dataset with a read-back receipt; the measured training, evaluation and S-scoring seconds per cell.

---

## H2 — VarTrace harder variant, the 1.2B stage

**Why.** The registered grid is 144 runs (3 scales × 2 sources × 2 optimizers × 4 regimes × 3 worlds).
The A100 has four cards on it: 300M source A is 24/24, source M is 4 running and 20 waiting, 520M
and 1.2B are parked behind as wait chains. At that rate 1.2B would start about two and a half days
from now and take about three more, and its checkpoints do not fit on the A100's data disk without
an archiver that is currently dead. On eight H100s it is roughly half a day.

**Scope: 1.2B only, both sources, 48 cells.** 300M and 520M stay on the A100. A pair of AdamW and
Muon cells always runs on one host class, which a whole scale on one host satisfies.

**Inputs: `todo/vt3h/harder_runtime_bundle/`**, 93 files with size and sha256 in its
`BUNDLE_MANIFEST.json`. It carries the derived runtime the A100 grid runs, the design
(sha256 `bb149bcb9b6207c3024143fcc5c5d777492baccb303eaf3cae5202369f8a2115`, unchanged), the pilot
gate evidence, the three source manifests and the sha256 of all 156 data files.

In order:

1. Verify the bundle against its manifest.
2. **Regenerate the data, into its final path**, with the bundle's `vt3h_generate.py`:
   `--world w --rotation w --seed 20261022 --family-offset 16` for w in 0, 1, 2. Compare with
   `data_sha256/rr_vartrace_v3_harder_d69.sha256`: all 108 `.jsonl` files must match byte for byte.
   `manifest.json`, `DATA_AUDIT.json`, `eval_plan.json` and `PROBE_NOVELTY.json` may differ only where
   they record an absolute path. Anything else is a stop. Then `vt3_audit.py` on all 12
   regime-worlds, each `status: pass`.
3. **Re-open the gate with the unmodified tool:**
   `pilot_calibrate.py --read mean pilot_gate/pilot_main_A pilot_gate/pilot_main_M` must end
   `GATE: accept` (source A 50.5, source M 53.3, band [30, 70]). The bundle holds that output from
   the A100 originals and from the shipped copy; the two are byte-identical. The knob was closed on
   2026-12-03 and is not re-opened. The shipped `COMPLETE.json` files contain per-optimizer numbers
   for the pilot pair; they are there so the gate tool can run, not to be read for a gap.
4. Source manifest: `manifests/EXPECTED_SOURCES_1.2b.json` names A100 paths and
   `OptimizerStudy/adamw_1.2b_4@573d75c1`. Derive a paths-only relocation as you did for 130M and
   verify both file manifests against your local 1.2B models.
5. Register fresh with `prepare_vt3h_campaign.py --task vt3 --size 1.2b`: `--phase SMOKE` first
   (`--sources A`, report directory named `smoke*`, or `gate_vt2.py` cannot find it), gate, drive,
   `smoke_summary_vt.py`; then `--phase MAIN`, one campaign per source. Worlds 0–2, world *w* on
   rotation *w*, order seed 20261022, the `_cov` regimes first. Use a fresh `--run-root`.
6. Learning rates come from the design, not from this file. After registration check that the
   campaigns read A: AdamW 3e-5, Muon 3e-4 and M: AdamW 3e-6, Muon 1e-4.

**Microbatch.** The A100 launcher passes `--microbatch 16` at every scale, but no VT3H cell has run
at 1.2B on any host, so 16 is untested there. The global batch is 64 either way. Record the value
you register; if 16 does not fit, say so in the amendment rather than changing it silently.

**Do not read an optimizer gap until both sources of the stage are complete.** The analysis is the
unmodified `vt3_analyze.py` at the final step, one campaign per source.

**Duplicate control.** The A100 holds an armed wait chain for 1.2B (`_vt3h_wait_1p2b.sh`), which
fires only after its 520M stage completes, at least two days out. **Publish the two 1.2B campaign
sha256 values in this folder as soon as the MAIN campaigns are registered**; the chain is disarmed
from this side on that evidence. If H100X cannot take the stage, say so and the chain stays.

**Checkpoints.** One 1.2B cell keeps about 18 GB. Archive to the public dataset under a new
campaign-hash namespace, as for coverage. The design keeps final-step weights "until world 0 is
exported", so world 0 is not to be deleted locally before that.

**Done when.** 48/48 cells with ten passing evaluation steps each and `S/<cell>/COMPLETE.json`; a
package under 30 MB (`CAMPAIGN.json`, every `workers/<cell>/STATUS.json`, every
`evaluations/<cell>/step*/COMPLETE.json`, the 12 `DATA_AUDIT.json`, `RUNTIME_PROVENANCE.json`; no
per-item `jsonl`) on the public dataset with a read-back receipt.

---

## H3 — iGSM spectral arms at 1.2B

Same design and rule as H1, at the scale where H100X is the home host: iGSM 1.2B blocks k0-o22 and
k2-o22 are its own campaigns, so the grid on k0-o22 stays inside one host class. Blocks k0-o21 and
k2-o21 ran their component arms on the OSU H100 (both 36/36); their spectral arms on `h100x` cross
host classes, waived and disclosed as in H1.

`igsm_spectral_h100x.py` refuses every scale but 300M by design. Extending it to 1.2B is authorised
here, **after** H1's grid has run through it once, so that the first production use of the runner is
the cheap scale. Start H3's grid as soon as H1's grid, S lanes and first selection round have passed.

---

## H4 — E1X4 4-scale, AdamW and Muon at 2× and 4×. Do not start yet.

`designs_4scale/DESIGN_E1X4_4SCALE.json`: per scale and budget, 8 cells = sources A/M ×
{AdamW, Muon} × blocks k0-o22/k2-o22, at 300M, 520M and 1.2B, budgets 2× (1364 steps,
`RR-surface-v4-E1long`) and 4× (2728 steps, `RR-surface-v4-E1x4`). 48 cells. Learning rates are the
682-step selections in the design, not retuned. The 1× cells are never re-run.

State at last contact with OSU: twelve campaigns frozen with `host: h200`; the 300M-2× smoke passed;
the 300M-2× main driver and a serial queue were waiting for cards 4–7, all held by other jobs. See
`AMENDMENT_E1X4_4SCALE_20261205.md`, which also records the failure that matters to anyone
registering this elsewhere: the stack copied from the v5 scale study carries the **1-pass** E1
contract, and each budget needs its own registered `surface_contract.py` (2×: sha256 `c3e78d2e…`,
4×: `d42bd9be…`) plus an evaluator that imports the stack's own `PROTOCOL`.

Why you cannot start: the compiled budget data (`data/rr_surface_v4_E1long`,
`data/rr_surface_v4_E1x4`), their audits and the two per-budget stacks exist only on the OSU volume,
and the OSU queue still names all twelve campaigns. Moving them needs OSU to be read first, for the
inputs and so that nothing is run twice. The handoff will be at campaign granularity: a campaign
with any claimed unit on OSU stays on OSU; the rest moves, the expensive scales first. A dated note
in this folder will name the scope and carry the inputs. **Until it exists, do not register E1X4.**

Useful now: fetch the 300M and 520M base models at the revisions in
`todo/vt3h/harder_runtime_bundle/manifests/EXPECTED_SOURCES_{300m,520m}.json`. H1, H4 and H5 all
need them.

---

## H5 — iGSM spectral arms at 520M

Same design and rule as H1. The 520M component blocks ran on the A100 (k0-o21, k0-o22, k2-o21) and
the A800 (k2-o22), so every 520M spectral cell on `h100x` crosses host classes, waived and disclosed.

**Inputs: `todo/igsm520m_delta_20261205/`** (added 2026-12-05, after the first version of this
file). The registered 520M campaign shares 49 of 49 code files and 15 of 18 data files with the 300M
one, byte for byte; the folder carries the three per-scale files, the 520M campaign as registered,
the model identity files, and a manifest that lists the 64 shared members by path and sha256 so they
can be checked against the 300M inputs already on H100X. Its `README.md` gives the model revisions,
the 520M learning rates and what remains open. The 3.2 GB base models are fetched by revision.

As in H3, extending `igsm_spectral_h100x.py` past 300M is authorised after H1's grid has run through
it once.

## H6 — E1X4 spectral arms at 4×

24 cells, 8 per scale (`spectral_4x` in the design), registered per scale once that scale's iGSM
decision from H1, H3 or H5 exists and its H4 campaigns are placed.

---

## Reporting

As before: one dated status file in this folder per change of state, machine-readable evidence under
`analysis/`, packages under 30 MB on the public dataset, and a failure reported with its log rather
than retried a third time. If a task here turns out to rest on a wrong premise, say so in a file;
task 3's premise was wrong on 2026-11-27 and H100X caught it.

What the other hosts are doing, so that nothing is duplicated:

| host | work |
|---|---|
| A100, GPUs 4–7 | VT3H 300M source M (running), then VT3H 520M (armed). GPUs 0–3 are another project's. |
| OSU H200 4–7, H100 0–3 | the E1X4 queue as registered, until the H4 handoff note says otherwise |
| H100X | this file |

The full inventory of what is finished and what is owed is in
`SUMMARY_AND_ALLOCATION_20261205.md`.
