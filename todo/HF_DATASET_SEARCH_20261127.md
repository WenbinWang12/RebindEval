# Hugging Face dataset discovery, 2026-11-27

GitHub contains the dataset upload workflow and a draft VarTrace v1 card.
Authenticated HF discovery subsequently found a private dataset. The earlier
empty public-account search did not establish that no dataset had been uploaded.
Private repository details, downloaded data and its verification receipt are
stored outside this public Git repository, under the persistent assets directory;
see `/gemini/user/private/RebindEval-session/START_HERE.md` for continuation.

## Evidence in this repository

- `hf_dataset_cards/hf_upload_dataset.py:5` takes an external SPEC.json with the
  repository owner/name and source-file mappings; no account is hardcoded.
- Lines 98–100 preserve existing visibility and create new datasets private by
  default unless `--public` is passed.
- Line 116 prints the successful upload's commit and dataset URL. No upload spec
  or successful receipt is tracked in the current Git tree.
- `hf_dataset_cards/vartrace-v1/README.md:67` names VarTrace v1, but the card is
  marked draft and does not specify a dataset repository namespace or revision.
- The root README says datasets are being prepared for release; the project page
  links the models-and-data collection. These public pages alone are insufficient
  to establish the actual private upload state.
- The eight design JSONs provide no HF dataset repository/revision. Their design
  parameters do not replace the original frozen campaign and file-hash lists.

## Discovery limits

Unauthenticated public searches returned no matching datasets for VarTrace,
vartrace-v1, RebindEval, rr_surface or Muon_reasoning. Authentication through the
requested China mirror succeeded and identified the private upload. The direct
HF authenticated endpoint first failed with proxy HTTP 503.

The discovered dataset snapshot contains training/dev data, probes, schedules,
a dataset card and MANIFEST.json. It contains no CAMPAIGN.json, decision directory
or frozen trainer/evaluator source. Download/manifest verification therefore
cannot by itself complete bootstrap or authorize replacement registrations.

No private dataset contents, private manifest, credential or token are published
by this documentation update.
