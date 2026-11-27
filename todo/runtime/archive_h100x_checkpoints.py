"""Archive full H100X checkpoints one cell at a time with bounded part uploads.

All local checkpoints are retained. Byte-identical numbered/final/best aliases
share content-addressed 400MB parts. A cell completes only when every part has
pinned-revision remote size/SHA evidence and the manifest is independently read
back. No GPU use, campaign/status edits, checkpoint deletion or public upload.
"""
import argparse
import base64
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import datetime
import fcntl
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import sys
import time

SPEC = importlib.util.spec_from_file_location('h100x_pipeline_archive', Path(__file__).with_name('h100x_pipeline.py'))
PIPELINE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PIPELINE)
SHA_RE = re.compile(r'[0-9a-f]{64}')
REV_RE = re.compile(r'[0-9a-f]{40}')
NAME_RE = re.compile(r'checkpoint-(?:[0-9]{4}|final|best)\.pt')
ENDPOINT = 'https://hf-mirror.com'
HF_HTTP_TIMEOUT = (20, 120)


def configure_hf_transport():
    """Use HF's supported per-thread backend with finite socket timeouts.

    LFS PUT passes no timeout in huggingface_hub 0.36.2. Session.send also
    handles prepared requests/redirects; an omitted or explicit None timeout
    gets a 20s connect / 120s read default. Explicit finite timeouts survive.
    """
    import requests
    from huggingface_hub import configure_http_backend

    class TimeoutSession(requests.Session):
        def send(self, request, **kwargs):
            timeout = kwargs.get('timeout')
            if timeout is None:
                kwargs['timeout'] = HF_HTTP_TIMEOUT
            elif isinstance(timeout, tuple):
                kwargs['timeout'] = tuple(default if value is None else value
                                          for value, default in zip(timeout, HF_HTTP_TIMEOUT))
            return super().send(request, **kwargs)

    class RedactHttpLog(logging.Filter):
        def filter(self, record):
            # HF's retry logger interpolates signed LFS URLs and raw exception
            # strings. Preserve a retry signal without publishing either.
            record.msg = 'Checkpoint HF HTTP transport event; request details withheld'
            record.args = ()
            record.exc_info = record.exc_text = record.stack_info = None
            return True

    logger = logging.getLogger('huggingface_hub.utils._http')
    if not any(getattr(item, '_checkpoint_transport_redaction', False) for item in logger.filters):
        redactor = RedactHttpLog()
        redactor._checkpoint_transport_redaction = True
        logger.addFilter(redactor)
    configure_http_backend(backend_factory=TimeoutSession)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return PIPELINE.sha(path)


def save(path, value):
    PIPELINE.save(path, value)


def identity(path):
    s = Path(path).stat()
    return s.st_size, s.st_mtime_ns


def completed_candidates(root):
    """Discover only manifests written after all named checkpoint copies finish."""
    base = Path(root) / 'reports/RR_E4F_20261121'
    paths = set(base.glob('*/*/*/*/CAMPAIGN.json'))
    for cp in sorted(paths):
        campaign = read(cp)
        stage = campaign.get('e4f', {}).get('stage', '')
        if (set(campaign.get('hosts', {})) != {'h100x'}
                or not (stage == 'components' or stage.startswith('spectral'))
                or any('smoke' in p.lower() for p in cp.relative_to(base).parts)):
            continue
        for cell in campaign.get('cells', []):
            manifest = Path(cell['run_dir']) / 'run_manifest.json'
            if not manifest.exists():
                continue
            try:
                run = read(manifest)
            except ValueError:
                continue  # Trainer writes the manifest last, without atomic rename.
            if run.get('status') == 'pass' and run.get('steps') == cell['steps']:
                yield cp, campaign, cell


def expected_aliases(cell):
    run = Path(cell['run_dir'])
    manifest_path = run / 'run_manifest.json'
    manifest = read(manifest_path)
    if manifest.get('status') != 'pass' or manifest.get('steps') != cell['steps']:
        raise ValueError('Training manifest is not complete for the registered cell')
    records = manifest.get('checkpoint_reports', [])
    if not records:
        raise ValueError('Training manifest lacks full checkpoint hashes')
    expected = {}
    for record in records:
        path = Path(record['path'])
        if path.resolve().parent != run.resolve() or not NAME_RE.fullmatch(path.name):
            raise ValueError('Checkpoint report points outside the registered run')
        if not SHA_RE.fullmatch(str(record.get('sha256', ''))):
            raise ValueError('Checkpoint report has invalid SHA256')
        if path.name in expected:
            raise ValueError('Training manifest repeats a numbered checkpoint')
        expected[path.name] = record['sha256']
    final_name = f"checkpoint-{cell['steps']:04d}.pt"
    if final_name not in expected:
        raise ValueError('Final numbered checkpoint is not hashed in the training manifest')
    expected['checkpoint-final.pt'] = expected[final_name]
    best = manifest.get('best_checkpoint')
    if best is not None:
        if (Path(best['path']).resolve() != (run / 'checkpoint-best.pt').resolve()
                or Path(best['source_path']).resolve().parent != run.resolve()
                or expected.get(Path(best['source_path']).name) != best.get('sha256')):
            raise ValueError('Best checkpoint provenance differs from its numbered source')
        expected['checkpoint-best.pt'] = best['sha256']
    # Include every full checkpoint actually present; unknown aliases are unsafe.
    actual = {p.name for p in run.glob('checkpoint-*.pt')}
    if actual != set(expected):
        raise ValueError('Full checkpoint files differ from the completed manifest')
    return manifest, expected


def checkpoint_aliases(campaign_path, campaign, cell):
    run = Path(cell['run_dir'])
    manifest_path = run / 'run_manifest.json'
    manifest, expected = expected_aliases(cell)
    groups = {}
    for name, digest in sorted(expected.items()):
        path = run / name
        before = identity(path)
        if sha(path) != digest or identity(path) != before:
            raise ValueError('Full checkpoint changed or does not match trainer SHA256')
        group = groups.setdefault(digest, {'sha256': digest, 'bytes': before[0], 'aliases': []})
        if group['bytes'] != before[0]:
            raise ValueError('Identical checkpoint hashes have different byte counts')
        group['aliases'].append(name)
    return {'schema': 'h100x-checkpoint-archive-v1', 'host_class': 'h100x',
            'campaign_sha256': sha(campaign_path), 'cell': cell['id'], 'step': cell['steps'],
            'task': campaign.get('e4f', {}).get('task'), 'size': campaign.get('size'),
            'stage': campaign.get('e4f', {}).get('stage'), 'block': campaign.get('e4f', {}).get('block'),
            'run_manifest_sha256': sha(manifest_path), 'recipe_hash': manifest.get('recipe_hash'),
            'data_hash': manifest.get('data_hash'), 'source_manifest': manifest.get('source_manifest'),
            'objects': list(groups.values())}


def remote_part_evidence(api, repo, path, revision, expected_bytes, expected_sha, work, token, *, downloader=None):
    """Pin evidence to a commit; LFS hashes address the bytes, not a mutable name."""
    if not REV_RE.fullmatch(str(revision)):
        raise ValueError('Checkpoint upload has no immutable revision')
    entries = bounded_remote(lambda: api.get_paths_info(repo, [path], repo_type='dataset', revision=revision), stage='part metadata')
    if len(entries) != 1 or getattr(entries[0], 'size', None) != expected_bytes:
        raise ValueError('Remote checkpoint part missing or byte count differs')
    entry = entries[0]
    lfs = getattr(entry, 'lfs', None)
    if lfs:
        field = lambda name: lfs.get(name) if isinstance(lfs, dict) else getattr(lfs, name, None)
        if field('size') != expected_bytes or field('sha256') != expected_sha:
            raise ValueError('Remote checkpoint LFS object SHA256 differs')
        method = 'pinned_remote_lfs_sha256_and_size'
    else:
        from huggingface_hub import hf_hub_url
        target = Path(work) / 'part-readback' / (expected_sha + '-' + hashlib.sha256(path.encode()).hexdigest() + '.bin')
        url = hf_hub_url(repo, path, repo_type='dataset', revision=revision, endpoint=api.endpoint)
        (downloader or PIPELINE.download_readback)(url, target, expected_bytes, expected_sha, token)
        method = 'pinned_download_sha256_and_size'
    return {'path': path, 'revision': revision, 'bytes': expected_bytes, 'sha256': expected_sha,
            'verification': method, 'remote_verified': True, 'endpoint': ENDPOINT}


def bounded_remote(call, *, attempts=3, sleep_fn=time.sleep, stage='remote request'):
    import requests
    for attempt in range(attempts):
        try:
            return call()
        except requests.RequestException as exc:
            status = getattr(getattr(exc, 'response', None), 'status_code', None)
            if status is not None and status not in (408, 409, 429) and status < 500:
                raise RuntimeError(f'Checkpoint {stage} refused with HTTP {status}') from None
            if attempt + 1 == attempts:
                raise RuntimeError(f'Checkpoint {stage} transport retries exhausted (HTTP {status}); local files retained') from None
            sleep_fn(min(5 * (attempt + 1), 10))


def provenance_record(path):
    payload = Path(path).read_bytes()
    return {'encoding': 'base64', 'bytes': len(payload),
            'sha256': hashlib.sha256(payload).hexdigest(),
            'payload': base64.b64encode(payload).decode('ascii')}


def decode_provenance(record):
    if record.get('encoding') != 'base64':
        raise ValueError('Checkpoint provenance encoding differs')
    payload = base64.b64decode(record['payload'], validate=True)
    if len(payload) != record['bytes'] or hashlib.sha256(payload).hexdigest() != record['sha256']:
        raise ValueError('Checkpoint provenance bytes fail verification')
    return payload


def upload_part(api, repo, digest, part, part_size, part_sha, offset, work, token):
    """One worker owns one immutable part and its distinct local remote receipt."""
    remote_path = f'checkpoints/objects/{digest}/{part.name}'
    local_receipt = part.with_suffix('.REMOTE.json')
    prior = read(local_receipt) if local_receipt.exists() else None
    if prior:
        if (prior.get('path'), prior.get('bytes'), prior.get('sha256')) != (remote_path, part_size, part_sha):
            raise ValueError('Checkpoint part receipt does not match local bytes')
        evidence = remote_part_evidence(api, repo, remote_path, prior['revision'], part_size, part_sha, work, token)
    else:
        current = bounded_remote(lambda: api.repo_info(repo, repo_type='dataset'), stage='repository metadata')
        if not current.private:
            raise ValueError('Checkpoint archive became public')
        existing = bounded_remote(lambda: api.get_paths_info(repo, [remote_path], repo_type='dataset', revision=current.sha), stage='part lookup')
        if existing:
            evidence = remote_part_evidence(api, repo, remote_path, current.sha, part_size, part_sha, work, token)
        else:
            commit = bounded_remote(lambda: api.upload_file(path_or_fileobj=str(part), path_in_repo=remote_path,
                repo_id=repo, repo_type='dataset', commit_message='Archive verified H100X full checkpoint part'), stage='part upload')
            evidence = remote_part_evidence(api, repo, remote_path, commit.oid, part_size, part_sha, work, token)
        # Persist successful evidence immediately, even if another worker fails.
        save(local_receipt, evidence)
    return {**evidence, 'offset': offset}


def archive_object(api, repo, obj, source, staging, work, token, cell_id, part_bytes, upload_workers, progress):
    before = identity(source)
    pending, records = {}, {}
    offset = index = contiguous_index = verified_bytes = 0
    full = hashlib.sha256()
    executor = ThreadPoolExecutor(max_workers=upload_workers, thread_name_prefix='checkpoint-part')

    def completed(block=False):
        nonlocal contiguous_index, verified_bytes
        ready = {future for future in pending if future.done()}
        if block and not ready:
            ready, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in sorted(ready, key=lambda f: pending[f]):
            part_index = pending.pop(future)
            records[part_index] = future.result()
            while contiguous_index in records:
                verified_bytes += records[contiguous_index]['bytes']
                contiguous_index += 1
            detail = {'active_cell': cell_id, 'object_sha256': obj['sha256'],
                      'verified_bytes': verified_bytes, 'total_bytes': obj['bytes'],
                      'remote_verified_bytes': sum(record['bytes'] for record in records.values()),
                      'upload_workers': upload_workers}
            print(json.dumps({'checkpoint_archive': cell_id, **detail}), flush=True)
            if progress:
                progress(detail)

    try:
        with source.open('rb') as stream:
            while offset < obj['bytes']:
                completed()
                if len(pending) >= upload_workers:
                    completed(block=True)
                # Never stage more than upload_workers new/unverified parts.
                # Verified payloads remain on disk alongside all source files.
                part = staging / f'part{index:04d}'
                part_size = min(part_bytes, obj['bytes'] - offset)
                h = hashlib.sha256()
                temporary = part.with_suffix('.writing')
                with temporary.open('wb') as output:
                    remaining = part_size
                    while remaining:
                        chunk = stream.read(min(8 << 20, remaining))
                        if not chunk:
                            raise ValueError('Checkpoint ended while staging parts')
                        output.write(chunk)
                        h.update(chunk)
                        full.update(chunk)
                        remaining -= len(chunk)
                    output.flush()
                    os.fsync(output.fileno())
                part_sha = h.hexdigest()
                if sha(temporary) != part_sha:
                    raise ValueError('Staged checkpoint part failed SHA256 verification')
                os.replace(temporary, part)
                completed()  # Observe a failure during disk staging before submitting more work.
                future = executor.submit(upload_part, api, repo, obj['sha256'], part,
                                         part_size, part_sha, offset, work, token)
                pending[future] = index
                offset += part_size
                index += 1
        while pending:
            completed(block=True)
        if full.hexdigest() != obj['sha256'] or identity(source) != before:
            raise ValueError('Full checkpoint changed while parts were archived')
        return [records[part_index] for part_index in range(index)]
    finally:
        # A failed part prevents further staging. Cancel queued work and drain
        # already-running requests, which can still preserve successful proofs.
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)


def archive_cell(api, repo, campaign_path, campaign, cell, work, token, *, part_bytes=400_000_000, progress=None, upload_workers=2):
    work = Path(work)
    if not 0 < part_bytes <= 400_000_000:
        raise ValueError('Checkpoint part size must be positive and no more than400MB')
    if upload_workers not in (1, 2, 3, 4):
        raise ValueError('Checkpoint upload worker count must be between 1 and 4')
    if api.endpoint.rstrip('/') != ENDPOINT:
        raise ValueError('Checkpoint uploads must use the HF mirror endpoint')
    registration = sha(campaign_path)
    cell_dir = work / 'cells' / registration / cell['id']
    done = cell_dir / 'COMPLETE.json'
    if done.exists():
        receipt = read(done)
        verify_cell_receipt(campaign_path, campaign, cell, cell_dir)
        if receipt.get('repo') != repo:
            raise ValueError('Checkpoint receipt belongs to a different repository')
        return receipt
    if not bounded_remote(lambda: api.repo_info(repo, repo_type='dataset'), stage='repository metadata').private:
        raise ValueError('Checkpoint archive must be private')
    manifest = checkpoint_aliases(campaign_path, campaign, cell)
    cell_dir.mkdir(parents=True, exist_ok=True)
    run = Path(cell['run_dir'])
    for obj in manifest['objects']:
        digest = obj['sha256']
        source = run / obj['aliases'][0]
        staging = work / 'objects' / digest
        staging.mkdir(parents=True, exist_ok=True)
        obj['parts'] = archive_object(api, repo, obj, source, staging, work, token,
                                      cell['id'], part_bytes, upload_workers, progress)
    # Copy small provenance bytes exactly into the private manifest for restoration.
    manifest['provenance'] = {'CAMPAIGN.json': provenance_record(campaign_path),
                              'run_manifest.json': provenance_record(run / 'run_manifest.json'),
                              'recipe.json': provenance_record(run / 'recipe.json')}
    if (manifest['provenance']['CAMPAIGN.json']['sha256'] != registration
            or manifest['provenance']['run_manifest.json']['sha256'] != manifest['run_manifest_sha256']):
        raise ValueError('Checkpoint provenance changed during archiving')
    manifest_path = cell_dir / 'MANIFEST.json'
    save(manifest_path, manifest)
    remote_manifest = f'checkpoints/cells/{registration}/{cell["id"]}/MANIFEST.json'
    commit = bounded_remote(lambda: api.upload_file(path_or_fileobj=str(manifest_path), path_in_repo=remote_manifest,
        repo_id=repo, repo_type='dataset', commit_message='Record verified H100X full checkpoint aliases and provenance'), stage='manifest upload')
    from huggingface_hub import hf_hub_url
    if not REV_RE.fullmatch(str(commit.oid)):
        raise ValueError('Checkpoint manifest upload has no immutable revision')
    target = cell_dir / 'MANIFEST.readback.json'
    PIPELINE.download_readback(hf_hub_url(repo, remote_manifest, repo_type='dataset', revision=commit.oid,
                              endpoint=api.endpoint), target, manifest_path.stat().st_size, sha(manifest_path), token)
    receipt = {'schema': 'h100x-checkpoint-archive-receipt-v1', 'status': 'pass',
               'campaign_sha256': registration, 'cell': cell['id'], 'step': cell['steps'],
               'private': True, 'repo': repo, 'manifest_path': remote_manifest,
               'manifest_revision': commit.oid, 'manifest_sha256': sha(manifest_path),
               'manifest_bytes': manifest_path.stat().st_size, 'endpoint': ENDPOINT,
               'upload_workers': upload_workers,
               'manifest_readback_verified': True, 'parts_remote_verified': True,
               'checkpoint_aliases': sum(len(x['aliases']) for x in manifest['objects']),
               'unique_checkpoint_objects': len(manifest['objects']),
               'unique_checkpoint_bytes': sum(x['bytes'] for x in manifest['objects']),
               'local_checkpoints_retained': True,
               'completed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    # The recovery entry point itself must survive loss of this host. Only the
    # remote verified copy can grant local completion; its upload revision is
    # recorded separately to avoid a receipt containing its own commit hash.
    pending = cell_dir / 'COMPLETE.pending.json'
    save(pending, receipt)
    receipt_sha, receipt_bytes = sha(pending), pending.stat().st_size
    remote_receipt = f'checkpoints/cells/{registration}/{cell["id"]}/COMPLETE.json'
    receipt_commit = bounded_remote(lambda: api.upload_file(path_or_fileobj=str(pending),
        path_in_repo=remote_receipt, repo_id=repo, repo_type='dataset',
        commit_message='Preserve verified H100X checkpoint recovery receipt'), stage='recovery receipt upload')
    if not REV_RE.fullmatch(str(receipt_commit.oid)):
        raise ValueError('Checkpoint recovery receipt upload has no immutable revision')
    readback_name = f'COMPLETE.readback.{receipt_sha}.json'
    PIPELINE.download_readback(hf_hub_url(repo, remote_receipt, repo_type='dataset',
        revision=receipt_commit.oid, endpoint=api.endpoint), cell_dir / readback_name,
        receipt_bytes, receipt_sha, token)
    save(cell_dir / 'RECEIPT_OFFHOST.json', {
        'schema': 'h100x-checkpoint-receipt-offhost-v1', 'status': 'pass',
        'private': True, 'endpoint': ENDPOINT, 'repo': repo, 'path': remote_receipt,
        'revision': receipt_commit.oid, 'bytes': receipt_bytes, 'sha256': receipt_sha,
        'readback_verified': True, 'readback_file': readback_name})
    os.replace(pending, done)
    return receipt


def verify_cell_receipt(campaign_path, campaign, cell, cell_dir):
    """Cheap acceptance binding to current trainer manifests; never rehash weights."""
    cell_dir, run = Path(cell_dir), Path(cell['run_dir'])
    receipt_path, manifest_path = cell_dir / 'COMPLETE.json', cell_dir / 'MANIFEST.json'
    receipt, manifest = read(receipt_path), read(manifest_path)
    digest = sha(campaign_path)
    trainer, expected = expected_aliases(cell)
    if (receipt.get('schema') != 'h100x-checkpoint-archive-receipt-v1'
            or receipt.get('status') != 'pass' or receipt.get('campaign_sha256') != digest
            or receipt.get('cell') != cell['id'] or receipt.get('step') != cell['steps']
            or not receipt.get('private') or not receipt.get('manifest_readback_verified')
            or not receipt.get('parts_remote_verified') or not receipt.get('local_checkpoints_retained')
            or receipt.get('endpoint') != ENDPOINT or not receipt.get('repo')
            or receipt.get('manifest_path') != f'checkpoints/cells/{digest}/{cell["id"]}/MANIFEST.json'
            or sha(manifest_path) != receipt.get('manifest_sha256')
            or manifest_path.stat().st_size != receipt.get('manifest_bytes')
            or sha(cell_dir / 'MANIFEST.readback.json') != receipt.get('manifest_sha256')
            or manifest.get('schema') != 'h100x-checkpoint-archive-v1'
            or manifest.get('campaign_sha256') != digest or manifest.get('cell') != cell['id']
            or manifest.get('step') != cell['steps'] or manifest.get('host_class') != 'h100x'
            or manifest.get('run_manifest_sha256') != sha(run / 'run_manifest.json')
            or not manifest.get('objects')
            or not REV_RE.fullmatch(str(receipt.get('manifest_revision')))):
        raise ValueError('Checkpoint archive receipt/manifest fails verification')
    for field in ('task', 'stage', 'block'):
        if manifest.get(field) != campaign.get('e4f', {}).get(field):
            raise ValueError('Checkpoint manifest registration identity differs')
    for field in ('recipe_hash', 'data_hash', 'source_manifest'):
        if manifest.get(field) != trainer.get(field):
            raise ValueError('Checkpoint manifest trainer provenance differs')
    provenance = manifest.get('provenance', {})
    if set(provenance) != {'CAMPAIGN.json', 'run_manifest.json', 'recipe.json'}:
        raise ValueError('Checkpoint manifest is missing original provenance bytes')
    for name, path in [('CAMPAIGN.json', campaign_path), ('run_manifest.json', run / 'run_manifest.json'),
                       ('recipe.json', run / 'recipe.json')]:
        if decode_provenance(provenance[name]) != Path(path).read_bytes():
            raise ValueError('Checkpoint manifest original provenance differs')
    names = [name for obj in manifest['objects'] for name in obj['aliases']]
    if sorted(names) != sorted(expected) or len(names) != len(set(names)):
        raise ValueError('Checkpoint archive aliases do not match registered run files')
    object_hashes = [obj['sha256'] for obj in manifest['objects']]
    if len(object_hashes) != len(set(object_hashes)):
        raise ValueError('Checkpoint manifest duplicates content objects')
    for obj in manifest['objects']:
        if (not SHA_RE.fullmatch(str(obj['sha256'])) or obj['bytes'] <= 0
                or not obj['parts'] or not obj['aliases']):
            raise ValueError('Checkpoint archive object is invalid')
        for name in obj['aliases']:
            if expected.get(name) != obj['sha256'] or (run / name).stat().st_size != obj['bytes']:
                raise ValueError('Checkpoint archived object differs from trainer hash or local size')
        offset = 0
        for index, part in enumerate(obj['parts']):
            if (part.get('offset') != offset or not part.get('remote_verified')
                    or part.get('endpoint') != ENDPOINT
                    or not REV_RE.fullmatch(str(part.get('revision')))
                    or not SHA_RE.fullmatch(str(part.get('sha256')))
                    or part.get('verification') not in ('pinned_remote_lfs_sha256_and_size', 'pinned_download_sha256_and_size')
                    or part.get('path') != f'checkpoints/objects/{obj["sha256"]}/part{index:04d}'
                    or not 0 < part.get('bytes', 0) <= 400_000_000):
                raise ValueError('Checkpoint archive part manifest fails verification')
            offset += part['bytes']
        if offset != obj['bytes']:
            raise ValueError('Checkpoint archive part sizes do not reconstruct the full object')
    if (receipt.get('unique_checkpoint_bytes') != sum(x['bytes'] for x in manifest['objects'])
            or receipt.get('unique_checkpoint_objects') != len(manifest['objects'])
            or receipt.get('checkpoint_aliases') != len(names)):
        raise ValueError('Checkpoint receipt totals differ from archived objects')
    proof_path = cell_dir / 'RECEIPT_OFFHOST.json'
    if not proof_path.exists():
        raise ValueError('Checkpoint recovery receipt lacks off-host verification')
    proof, receipt_sha = read(proof_path), sha(receipt_path)
    readback_name = f'COMPLETE.readback.{receipt_sha}.json'
    if (proof.get('schema') != 'h100x-checkpoint-receipt-offhost-v1'
            or proof.get('status') != 'pass' or not proof.get('private')
            or proof.get('endpoint') != ENDPOINT or proof.get('repo') != receipt['repo']
            or proof.get('path') != f'checkpoints/cells/{digest}/{cell["id"]}/COMPLETE.json'
            or not REV_RE.fullmatch(str(proof.get('revision')))
            or proof.get('sha256') != receipt_sha or proof.get('bytes') != receipt_path.stat().st_size
            or not proof.get('readback_verified') or proof.get('readback_file') != readback_name
            or not (cell_dir / readback_name).exists()
            or sha(cell_dir / readback_name) != receipt_sha):
        raise ValueError('Checkpoint recovery receipt off-host verification differs')
    return receipt


def collect_task_receipt(root, task, work):
    """Pipeline import helper: require archived checkpoints for all formal cells."""
    expected_blocks = {'igsm': ('k0-o22', 'k2-o22'), 'vartrace': ('k2-o22',)}[task]
    records, pending, campaigns = [], [], {}
    for block in expected_blocks:
        cp = Path(root) / 'reports/RR_E4F_20261121' / task / '1.2b/components' / block / 'CAMPAIGN.json'
        if not cp.exists():
            pending.append(block)
            continue
        campaign = read(cp)
        digest = sha(cp)
        campaigns[block] = digest
        if (len(campaign.get('cells', [])) != 36 or len({c['id'] for c in campaign['cells']}) != 36
                or set(campaign.get('hosts', {})) != {'h100x'}
                or any(campaign.get('e4f', {}).get(k) != v for k, v in
                       {'task': task, 'size': '1.2b', 'stage': 'components', 'block': block}.items())):
            raise ValueError('Checkpoint coverage registration identity differs')
        for cell in campaign['cells']:
            receipt_path = Path(work) / 'cells' / digest / cell['id'] / 'COMPLETE.json'
            if not receipt_path.exists():
                pending.append(cell['id'])
                continue
            receipt = verify_cell_receipt(cp, campaign, cell, receipt_path.parent)
            records.append({'cell': cell['id'], 'receipt_sha256': sha(receipt_path),
                            'manifest_sha256': receipt['manifest_sha256'],
                            'unique_checkpoint_bytes': receipt['unique_checkpoint_bytes']})
    return {'status': 'PASS' if not pending and len(records) == 36 * len(expected_blocks) else 'PENDING',
            'task': task, 'archived_cells': len(records), 'verified_cells': len(records),
            'expected_cells': 36 * len(expected_blocks), 'campaigns': campaigns,
            'unique_checkpoint_bytes': sum(r['unique_checkpoint_bytes'] for r in records),
            'pending': pending, 'receipts': records}


def verify_task_receipt(root, task, work):
    result = collect_task_receipt(root, task, work)
    receipt_path = Path(work) / task / 'CHECKPOINTS_RECEIPT.json'
    if not receipt_path.exists():
        result['status'] = 'PENDING'
        return result
    aggregate = read(receipt_path)
    if aggregate.get('status') == 'PASS' and aggregate != result:
        raise ValueError('Persisted checkpoint aggregate differs from verified cell evidence')
    if aggregate != result or result['status'] != 'PASS':
        result['status'] = 'PENDING'
        return result
    result['receipt_path'] = str(receipt_path)
    result['receipt_sha256'] = sha(receipt_path)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--repo', required=True)
    ap.add_argument('--watch', action='store_true')
    ap.add_argument('--upload-workers', type=int, choices=range(1, 5), default=2)
    ap.add_argument('--poll-seconds', type=float, default=60)
    a = ap.parse_args()
    permanent = Path('/gemini/user/private').resolve()
    if not a.work.resolve().is_relative_to(permanent):
        ap.error('--work must be under /gemini/user/private')
    token = os.environ.get('HF_TOKEN')
    if not token:
        ap.error('HF_TOKEN must be supplied only in process environment')
    a.work.mkdir(parents=True, exist_ok=True)
    configure_hf_transport()
    from huggingface_hub import HfApi
    api = HfApi(token=token, endpoint=ENDPOINT)
    with (a.work / 'archiver.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            failures, completed = [], []
            for cp, campaign, cell in completed_candidates(a.root):
                key = a.work / 'cells' / sha(cp) / cell['id']
                try:
                    if not (key / 'COMPLETE.json').exists():
                        save(a.work / 'STATUS.json', {'status': 'UPLOADING', 'active_cell': cell['id'],
                             'archived_cells_this_scan': len(completed), 'upload_workers': a.upload_workers,
                             'checked_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
                    def progress(detail):
                        save(a.work / 'STATUS.json', {'status': 'UPLOADING', **detail,
                             'archived_cells_this_scan': len(completed), 'upload_workers': a.upload_workers,
                             'checked_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
                    receipt = archive_cell(api, a.repo, cp, campaign, cell, a.work, token, progress=progress, upload_workers=a.upload_workers)
                    completed.append(receipt)
                    for task in ('igsm', 'vartrace'):
                        aggregate = collect_task_receipt(a.root, task, a.work)
                        aggregate.pop('receipt_path', None)
                        aggregate.pop('receipt_sha256', None)
                        save(a.work / task / 'CHECKPOINTS_RECEIPT.json', aggregate)
                except Exception as exc:
                    # Do not emit URL/token-bearing exception strings.
                    status = getattr(getattr(exc, 'response', None), 'status_code', None)
                    failure = {'cell': cell['id'], 'campaign_sha256': sha(cp),
                               'error_type': type(exc).__name__, 'http_status': status,
                               'failed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
                    # Only our own fixed diagnostic messages are safe to publish.
                    message = str(exc)
                    if type(exc) in (ValueError, RuntimeError) and message.startswith(('Checkpoint ', 'Full checkpoint ', 'Training manifest ', 'Final numbered ', 'Best checkpoint ', 'Identical checkpoint ', 'Remote checkpoint ', 'Staged checkpoint ', 'Existing checkpoint ', 'Archive readback ', 'Off-host archive ', 'Partial archive ')):
                        failure['reason'] = message
                    previous = read(key / 'FAILURE.json') if (key / 'FAILURE.json').exists() else {}
                    failure['attempt'] = previous.get('attempt', 0) + 1
                    save(key / 'FAILURE.json', failure)
                    failures.append(failure)
                    # No unbounded cell retry. Root can diagnose and explicitly
                    # resume archiving; this never reruns a scientific cell.
                    save(a.work / 'STATUS.json', {'status': 'FAILED', 'failures': failures,
                         'archived_cells_this_scan': len(completed), 'upload_workers': a.upload_workers})
                    print(json.dumps(failure), flush=True)
                    return 1
            save(a.work / 'STATUS.json', {'status': 'WAITING' if a.watch else 'PASS',
                 'archived_cells_this_scan': len(completed), 'upload_workers': a.upload_workers,
                 'unique_checkpoint_bytes_this_scan': sum(x['unique_checkpoint_bytes'] for x in completed),
                 'checked_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
            if not a.watch:
                return 0
            time.sleep(min(60, max(1, a.poll_seconds)))


if __name__ == '__main__':
    raise SystemExit(main())
