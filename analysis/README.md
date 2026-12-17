# Readings

Each folder holds results, a summary and either the input curves or a record of their SHA256 hashes.
The appendix readers in [`../tools/analysis/`](../tools/analysis/) use long-format CSV curves and
2,000 bootstrap draws over families and blocks. The matched-loss and public-checkpoint comparisons
use 10,000 paired draws. Each reading documents its own inputs and estimator.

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
| [`vartrace_equal_fit_reading_20261217/`](vartrace_equal_fit_reading_20261217/) | Corrected VarTrace interaction at matched training loss for eight settings, with the earlier calculation for comparison | Table 1, Equal fit |
| [`open_weight_vartrace_12_reading_20261217/`](open_weight_vartrace_12_reading_20261217/) | Twelve public base checkpoints after one epoch and at matched loss, including the 124 learning-rate candidates and 48 replays | exploratory extension |
| [`open_weight_vartrace_reading_20261217/`](open_weight_vartrace_reading_20261217/) | Earlier ten-checkpoint comparison after one epoch, retained with its original data package | exploratory extension |

Run each `run.sh` from the repository root with Python 3.10 or later and NumPy. The public-checkpoint scripts
also use curl to fetch the evaluation records. Outputs go to `<folder>/rerun/` or the directory supplied
as the first argument. At 1.2B the one-epoch iGSM
values of the repetition reading are the final-step accuracies of the one-epoch runs (`curves/1.2b_x1_final_units_as_curves.csv`),
written as curve rows at step 682; the readers pair units within a family and resample whole families, so the
estimates and intervals are the same as with per-step curves.
