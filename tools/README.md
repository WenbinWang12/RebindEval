# Tools

| folder | content |
|:--|:--|
| [`e4f_code/igsm/`](e4f_code/igsm/), [`e4f_code/vartrace/`](e4f_code/vartrace/) | the trainer (`train_surface.py`: AdamW, Muon, the component arms and the spectral arms $U\Sigma^pV^\top$), the evaluators, the VarTrace generator (`vt_generate.py`, `vt_task.py`), campaign preparation, learning-rate selection (`select_lr_scale.py`, `select_lr_vt.py`) and the per-block analysis (`analyze_e1.py`, `vt_analyze.py`). `TRAINER_CODE_SHA256.json` lists the files the trainer checks before it starts. |
| [`analysis/`](analysis/) | the readers of [`../analysis/`](../analysis/): `e4f_igsm_spectral_read.py` (spectral arms at matched loss), `e1x4_4scale_analyze.py` and `e1x4_4scale_spectral_analyze.py` (repetition), `vt3_analyze.py` with `vt_rescore.py` (coverage variant), `vt_curves_rescore.py`, `dw_means_extract.py` and `dw_merge_followups.py` (update spectra), `e4s_analyze.py` (the 130M estimator the others copy) |
| [`stage/`](stage/) | campaign helpers of the component and spectral arms: `prepare_e4f_campaign.py`, `e4f_select_spectral_lr.py` (the selection rule of `DESIGN_E4F.json`), `e4f_shares.py` (share of hidden parameters per subset), `e4f_keep_spectra.py` (saves $\Delta W$ spectra), `make_e4f_code.py` |
| [`rolewise/`](rolewise/) | the hold-out rule, compiler extension and audit of role-wise iGSM, with tests |
| [`paper_figs/`](paper_figs/) | scripts that turn readings into the tables and figures of the paper |
| [`packaging/`](packaging/) | `vt_final_rescore.py`, the final-step VarTrace rescoring |
| [`open_adamw_vt/`](open_adamw_vt/) | [Twelve public base checkpoints](../analysis/open_weight_vartrace_12_reading_20261217/) on VarTrace, with pinned releases, training, learning-rate search, paired evaluation, [selected-rate commands](open_adamw_vt/selected.py) and [matched-loss replays](open_adamw_vt/equalfit/PROTOCOL.md). The [original four-scale correction](../analysis/vartrace_equal_fit_reading_20261217/) uses the same [interaction estimator](open_adamw_vt/equalfit/analyze.py). |

The scripts take the project root as the working directory and expect the layout `data/`, `reports/`, `runs/` and
`scripts/` below it. Paths in campaign records are relative to that root.

Logging to Weights & Biases follows the campaign record: `wandb_mode` is `online` or `offline`, and `wandb_entity`
is `null`, which means the default entity of the account in use. In online mode the worker and the evaluators read
the API key from the file `.wandb_api_key` in the project root. `worker_e1.py` differs by two lines from the file
the runs used (SHA256 `d82dc2d20a5b4dd7187d72c7e318dff24d0fcf1ad371a572dc6b13a5e6720e63` in the campaign records):
it drops an empty `WANDB_ENTITY` from the environment of the trainer.
