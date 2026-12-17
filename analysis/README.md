# Readings

Each folder holds one reading: the numbers it produced (`*.json`, with a `*.md` summary), and either its input
curves with a `run.sh` that recomputes it, or an `INPUTS.json` that records the inputs and their SHA256. Curves are
long-format CSV files with one row per cell, evaluation step, probe and unit. The readers are in
[`../tools/analysis/`](../tools/analysis/), and every number they print is a mean over evaluation units and blocks
with a bootstrap interval over families and blocks (2000 draws, fixed seed).

| folder | what it reads | paper |
|:--|:--|:--|
| [`e4f_igsm_spectral_reading_20261215/`](e4f_igsm_spectral_reading_20261215/) | iGSM spectral arms ($p$ = 0, 0.5, 1) at 300M, 520M and 1.2B, Rebind at matched training loss and at the final step; most frequent tier (`E4F_IGSM_SPECTRAL_RESULTS`) and all tiers (`_level_all`) | Table `tab:vtspec` (iGSM rows), Appendix on the update rule |
| [`e4f_igsm_130m_components_20261210/`](e4f_igsm_130m_components_20261210/) | iGSM 130M component arms (Muon on a subset of the hidden matrices) | Table `tab:igsmcomp`, 130M column |
| [`e1x4_4scale_reading_20261206/`](e1x4_4scale_reading_20261206/) | iGSM after 1, 2 and 4 epochs, Muon against AdamW, 300M and 520M | Table `tab:passes` |
| [`e1x4_4scale_reading_1p2b_20261215/`](e1x4_4scale_reading_1p2b_20261215/) | the same at 1.2B | Table `tab:passes` |
| [`e1x4_4scale_spectral_300m_reading_20261215/`](e1x4_4scale_spectral_300m_reading_20261215/), [`..._520m_reading_20261210/`](e1x4_4scale_spectral_520m_reading_20261210/), [`..._1p2b_reading_20261215/`](e1x4_4scale_spectral_1p2b_reading_20261215/) | iGSM spectral arms after four epochs, against Muon | Table `tab:passes`, repetition appendix |
| [`rolewise_300m_reading_20261207/`](rolewise_300m_reading_20261207/), [`rolewise_520m_reading_20261207/`](rolewise_520m_reading_20261207/), [`rolewise_1p2b_reading_20261207/`](rolewise_1p2b_reading_20261207/) | role-wise iGSM: trained against held-out role-name pairs | role-wise appendix |
| [`vt3h_300m_A_reading_20261206/`](vt3h_300m_A_reading_20261206/), [`vt3h_300m_M_reading_20261206/`](vt3h_300m_M_reading_20261206/), [`vt3h_520m_A_reading_20261206/`](vt3h_520m_A_reading_20261206/), [`vt3h_520m_M_reading_20261207/`](vt3h_520m_M_reading_20261207/), [`vt3w_M_reading_20261204/`](vt3w_M_reading_20261204/) | VarTrace coverage variant (which names keep one role, which pairs are new) | coverage appendix |
| [`vt_spectral_curves_valid_20261206/`](vt_spectral_curves_valid_20261206/) | VarTrace spectral and component curves, valid-derivation scoring | Table `tab:vtspec` (VarTrace rows) |
| [`dw_spectra_summaries_20261206/`](dw_spectra_summaries_20261206/), [`dw_spectra_vartrace_300m_20261207/`](dw_spectra_vartrace_300m_20261207/) | singular values of the fine-tuning update $\Delta W$ | update-spectrum figure |
| [`open_weight_vartrace_reading_20261217/`](open_weight_vartrace_reading_20261217/) | VarTrace fine-tuning of ten public base checkpoints (eight pretrained with AdamW, two with Muon), AdamW against Muon with a learning-rate search per optimizer; its reader is [`../tools/open_adamw_vt/`](../tools/open_adamw_vt/) and its intervals use 10,000 draws | exploratory, not in the paper |

Run every `run.sh` from the repository root with Python 3.10 or later and NumPy. It writes to `<folder>/rerun/`
(or to the directory given as its argument), so the result can be compared byte for byte with the published one. At 1.2B the one-epoch iGSM
values of the repetition reading are the final-step accuracies of the one-epoch runs (`curves/1.2b_x1_final_units_as_curves.csv`),
written as curve rows at step 682; the readers pair units within a family and resample whole families, so the
estimates and intervals are the same as with per-step curves.
