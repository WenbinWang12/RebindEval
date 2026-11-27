# Private full checkpoint archive

`archive_h100x_checkpoints.py` uploads completed **formal** H100X full checkpoints
through `https://hf-mirror.com` to the existing private HF dataset. The latest
operator instruction excludes smoke checkpoints. Discovery accepts registered
`components` and `spectral*` stages under the supplied frozen project root, after
the trainer writes a passing `run_manifest.json`. The task 01/02 integration
requires exactly 72 IGSM and 36 VarTrace formal cells. Later spectral campaigns
in the separate `a100-project` tree require an uploader pointed at that root and
separate acceptance coverage; task 01/02 receipts do not count them.

A full checkpoint preserves the trainer's original pickle archive byte for byte,
including model, optimizers, schedulers, RNG, data cursor, configuration and source
provenance. Every numbered full state in `checkpoint_reports`, plus its final/best
aliases, is included. Exact SHA256 duplicates share one object; distinct numbered
states are retained separately. Weight-only evaluation snapshots are outside this
full-checkpoint archive. No checkpoint or staging payload is deleted, and no frozen
campaign, worker status or scientific retry is changed.

Each object is streamed into at most 400,000,000-byte parts, hashed locally and
uploaded to `checkpoints/objects/<full-sha256>/partNNNN`. One cell is active at a
time, with two part uploads by default; `--upload-workers` accepts 1 through 4.
Measured serial production traffic was about 20 MB/s, motivating two workers;
higher concurrency still requires measurement. No more than the configured
worker count of new/unverified parts can be pending. Every successful staged
payload remains on disk alongside its immutable receipt and all source files.
Each part is
checked at an immutable HF commit using remote LFS size and SHA256. If the mirror
does not return LFS evidence, the part is independently downloaded and hashed.
The receipt records which method was used: LFS evidence is **not** described as a
full payload download. Its manifest is always independently downloaded and hashed.
Raw original campaign, run manifest and recipe bytes are embedded as base64 with
size/SHA256 so restoration reproduces their exact hashes.

Activation uses a token already present in process environment; never put it in a
command argument, repository file or log. `--work` must be on permanent storage.
The uploader uses a nonblocking exclusive lock and never runs GPU work:

```bash
PY=/gemini/user/private/RebindEval-assets/envs/rebind-h100x/bin/python
G=/gemini/user/private/RebindEval
R=/gemini/user/private/RebindEval-frozen/project
OUT=/gemini/user/private/RebindEval-results/checkpoints_20261128
export TMPDIR=/gemini/user/private/RebindEval-assets/tmp
export HF_ENDPOINT=https://hf-mirror.com

"$PY" -I -B "$G/todo/runtime/archive_h100x_checkpoints.py" \
  --root "$R" --work "$OUT" \
  --repo WUrbane/rebindeval-h100x-results-20261128 --upload-workers 2 --watch
```

`STATUS.json` reports the active cell, full object hash, `upload_workers`,
`verified_bytes` and `total_bytes` after each completed part. `verified_bytes`
counts only contiguous verified bytes starting at offset zero; separately,
`remote_verified_bytes` includes verified parts that finish out of order.
Manifest parts always retain source order. The uploader validates trainer hashes before
upload, verifies the full object hash again during splitting, and retains
per-part immutable remote receipts. An interrupted upload can resume by
validating existing part receipts/remote objects without reuploading successful
parts. The official HF `configure_http_backend` hook supplies a separate
`requests.Session` per thread. Missing or `None` socket timeouts become 20 seconds
for connecting and 120 seconds for reading; explicit finite timeouts are
preserved, and `None` tuple components receive those defaults. This covers HF API
requests and LFS PUTs. Requests retains its usual environment proxies, TLS checks
and supplied authorization. These are socket inactivity limits, not a total
upload duration limit. HF's HTTP retry logger is redacted because its original
messages include signed upload URLs; sanitized archive stage failures remain.

Read-only metadata and uploads allow three outer transient network attempts.
HF 0.36.2 LFS adds up to five internal retries per call (at most 18 socket attempts
across the three outer calls); downloaded streams allow twelve bounded resumable
attempts. Integrity
failures stop new staging immediately, cancel queued work and drain already
running requests so their successful receipts remain reusable. Exhausted
transport retries write a sanitized
`FAILURE.json` and stop this uploader; active GPU work continues. Restart only
after examining that failure. A transport retry never reruns a scientific cell.

Per-cell `COMPLETE.json` records private repo, mirror endpoint, pinned manifest
revision/path/size/hash, verified alias/object/byte counts and retained-local-files
status. The exact receipt is also uploaded to
`checkpoints/cells/<campaign-sha256>/<cell>/COMPLETE.json` and independently
downloaded at its immutable revision before local completion is published.
`RECEIPT_OFFHOST.json` records this separate upload/readback proof, which acceptance
also verifies. Thus the recovery entry point survives loss of this host; it can
be retrieved directly from the private dataset. No self-referential commit hash
is embedded in the uploaded receipt.
`igsm/CHECKPOINTS_RECEIPT.json` and `vartrace/CHECKPOINTS_RECEIPT.json`
aggregate exact formal coverage. Acceptance checks bind these receipts to current
campaign bytes, trainer manifest bytes and hashes, raw recipe provenance, all
expected aliases/file sizes, and part offsets/hashes/revisions. These cheap polls
do not repeatedly hash multi-GB checkpoints. The pipeline and public status
publisher use this same verifier; a stale success aggregate cannot pass.

Restore using just a saved per-cell `COMPLETE.json`, the private dataset and token;
the original source tree or local manifest is unnecessary:

```bash
"$PY" -I -B "$G/todo/runtime/restore_h100x_checkpoints.py" \
  --receipt /gemini/user/private/saved-cell-COMPLETE.json \
  --out /gemini/user/private/restored-cell \
  --work /gemini/user/private/restore-staging
```

Restoration downloads pinned manifest/parts through the mirror, verifies every
part and assembled full object, recreates aliases by hardlink or byte copy, and
restores original provenance JSON bytes. It never loads pickle contents. The final
output must be new and is published only after verification. Interrupted downloads
leave reusable parts and optional uniquely named staging directories; retrying the
same command does not require deleting checkpoints. Retrieve the per-cell receipt
from the private dataset path above if the local host or source tree is lost.

Validation is synthetic CPU-only: 29 focused tests cover deduplication, multiple
states, alias/hash corruption, private endpoint enforcement, pinned LFS evidence,
download fallback, bounded transport errors, interrupted upload resume, exact
coverage/aggregate binding, independently verified remote recovery receipts,
restoration from their remote bytes, corruption rejection, out-of-order part
completion, bounded concurrency/staging, failure drain/resume, thread-local
timeout enforcement, and signed-URL log redaction. These
checks do not establish that a real multi-GB upload has completed; report production
archive counts and remote evidence separately after the first formal checkpoint.
