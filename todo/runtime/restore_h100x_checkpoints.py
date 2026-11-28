"""Restore a private H100X cell checkpoint manifest into a NEW directory.

Downloads pinned content-addressed parts via hf-mirror, verifies every part and
assembled full checkpoint SHA256, then recreates every recorded named alias.
Never loads a pickle checkpoint or overwrites an existing output directory.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import uuid

SPEC = importlib.util.spec_from_file_location('checkpoint_archive', Path(__file__).with_name('archive_h100x_checkpoints.py'))
ARCHIVE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ARCHIVE)


def restore_manifest(manifest, repo, output, work, token, *, downloader=None):
    from huggingface_hub import hf_hub_url
    output, work = Path(output), Path(work)
    if output.exists():
        raise FileExistsError('Restoration output must be a new directory')
    if manifest.get('schema') != 'h100x-checkpoint-archive-v1' or not manifest.get('objects'):
        raise ValueError('Invalid checkpoint restoration manifest')
    aliases = [name for obj in manifest['objects'] for name in obj['aliases']]
    if len(set(aliases)) != len(aliases) or any(not ARCHIVE.NAME_RE.fullmatch(n) for n in aliases):
        raise ValueError('Unsafe or duplicate checkpoint aliases')
    provenance = manifest.get('provenance', {})
    if set(provenance) != {'CAMPAIGN.json', 'run_manifest.json', 'recipe.json'}:
        raise ValueError('Original checkpoint provenance missing')
    originals = {name: ARCHIVE.decode_provenance(value) for name, value in provenance.items()}
    if (hashlib.sha256(originals['CAMPAIGN.json']).hexdigest() != manifest['campaign_sha256']
            or hashlib.sha256(originals['run_manifest.json']).hexdigest() != manifest['run_manifest_sha256']):
        raise ValueError('Checkpoint provenance identity differs')
    objects = work / 'objects'
    objects.mkdir(parents=True, exist_ok=True)
    restored = []
    for obj in manifest['objects']:
        digest = obj['sha256']
        if not ARCHIVE.SHA_RE.fullmatch(digest) or obj['bytes'] <= 0:
            raise ValueError('Invalid checkpoint object identity')
        assembled = objects / (digest + '.pt')
        temporary = assembled.with_suffix('.assembling')
        total, full = 0, hashlib.sha256()
        with temporary.open('wb') as target:
            for index, part in enumerate(obj['parts']):
                if (part['offset'] != total or not ARCHIVE.REV_RE.fullmatch(part['revision'])
                        or not ARCHIVE.SHA_RE.fullmatch(part['sha256'])
                        or part['path'] != f'checkpoints/objects/{digest}/part{index:04d}'
                        or part.get('endpoint') != ARCHIVE.ENDPOINT
                        or not 0 < part['bytes'] <= 400_000_000 or total + part['bytes'] > obj['bytes']):
                    raise ValueError('Checkpoint parts have invalid ordering or provenance')
                local = work / 'parts' / part['sha256']
                url = hf_hub_url(repo, part['path'], repo_type='dataset', revision=part['revision'],
                                 endpoint='https://hf-mirror.com')
                (downloader or ARCHIVE.PIPELINE.download_readback)(url, local, part['bytes'], part['sha256'], token)
                if local.stat().st_size != part['bytes'] or ARCHIVE.sha(local) != part['sha256']:
                    raise ValueError('Downloaded checkpoint part differs')
                with local.open('rb') as stream:
                    for chunk in iter(lambda: stream.read(8 << 20), b''):
                        target.write(chunk)
                        full.update(chunk)
                total += part['bytes']
            target.flush()
            os.fsync(target.fileno())
        if total != obj['bytes'] or full.hexdigest() != digest or ARCHIVE.sha(temporary) != digest:
            raise ValueError('Assembled full checkpoint SHA256 or byte count differs')
        os.replace(temporary, assembled)
        restored.append({'sha256': digest, 'bytes': obj['bytes'], 'aliases': obj['aliases']})
    # Publish only after all bytes verify. Interrupted attempts leave reusable
    # parts/objects and an optional uniquely named staging tree, never output.
    staging = output.with_name(output.name + '.partial-' + uuid.uuid4().hex)
    staging.mkdir(parents=True)
    for obj in restored:
        assembled = objects / (obj['sha256'] + '.pt')
        for name in obj['aliases']:
            destination = staging / name
            try:
                os.link(assembled, destination)
            except OSError:
                shutil.copyfile(assembled, destination)
            if destination.stat().st_size != obj['bytes'] or ARCHIVE.sha(destination) != obj['sha256']:
                raise ValueError('Restored named checkpoint differs')
    for name, payload in originals.items():
        (staging / name).write_bytes(payload)
    receipt = {'status': 'pass', 'campaign_sha256': manifest['campaign_sha256'], 'cell': manifest['cell'],
               'unique_objects': len(restored), 'aliases': len(aliases), 'objects': restored}
    ARCHIVE.save(staging / 'RESTORED.json', receipt)
    if output.exists():
        raise FileExistsError('Restoration output appeared during verification')
    os.rename(staging, output)
    return receipt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--receipt', type=Path, required=True, help='Uploader cell COMPLETE.json')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--work', type=Path, required=True)
    a = ap.parse_args()
    permanent = Path('/gemini/user/private').resolve()
    if any(not p.resolve().is_relative_to(permanent) for p in (a.out, a.work)):
        ap.error('--out and --work must be on permanent storage')
    token = os.environ.get('HF_TOKEN')
    if not token:
        ap.error('HF_TOKEN must be supplied only in process environment')
    receipt = ARCHIVE.read(a.receipt)
    if (receipt.get('schema') != 'h100x-checkpoint-archive-receipt-v1'
            or receipt.get('status') != 'pass' or not ARCHIVE.archived_visibility_ok(receipt)
            or not receipt.get('manifest_readback_verified') or not receipt.get('parts_remote_verified')
            or receipt.get('endpoint') != ARCHIVE.ENDPOINT
            or not ARCHIVE.SHA_RE.fullmatch(str(receipt.get('manifest_sha256')))
            or receipt.get('manifest_bytes', 0) <= 0):
        raise ValueError('Checkpoint receipt is not verified archive evidence')
    from huggingface_hub import HfApi, hf_hub_url
    api = HfApi(token=token, endpoint='https://hf-mirror.com')
    # Restoration only reads pinned revisions; it works whether the source is
    # still private or was later made public by the operator.
    ARCHIVE.bounded_remote(lambda: api.repo_info(receipt['repo'], repo_type='dataset'), stage='restore repository metadata')
    if not ARCHIVE.REV_RE.fullmatch(receipt['manifest_revision']):
        raise ValueError('Manifest revision is not immutable')
    downloaded = a.work / 'MANIFEST.readback.json'
    ARCHIVE.PIPELINE.download_readback(hf_hub_url(receipt['repo'], receipt['manifest_path'],
        repo_type='dataset', revision=receipt['manifest_revision'], endpoint='https://hf-mirror.com'),
        downloaded, receipt['manifest_bytes'], receipt['manifest_sha256'], token)
    manifest = ARCHIVE.read(downloaded)
    if manifest.get('campaign_sha256') != receipt['campaign_sha256'] or manifest.get('cell') != receipt['cell']:
        raise ValueError('Downloaded checkpoint manifest identity differs')
    result = restore_manifest(manifest, receipt['repo'], a.out, a.work, token)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
