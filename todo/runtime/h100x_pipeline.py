"""Check E4F acceptance and optionally package/archive before starting the next task.

Never edits campaigns, clears markers, retries workers, or terminates processes. A
missing campaign is pending, never zero-work success. Use --wait for a supervisor;
without it, the command returns 2 for pending or 1 for failed acceptance.
On retention failure it pauses only launchers; active workers can finish.
"""
import argparse
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import zipfile

E4F = 'RR_E4F_20261121'
BLOCKS = {'igsm': ('k0-o22', 'k2-o22'), 'vartrace': ('k2-o22',)}
# This is the original, unchanged two-cell smoke. The operator authorized one
# evaluation recovery after fixing NetworkX, preserving both earlier failures.
AUTHORIZED_SMOKE_CAMPAIGN = 'cc367b1ccae4ddd50cd587906c8d0e9e6d2e24a045089267fc7c3589cab72b2f'
AUTHORIZED_SMOKE_CELLS = {
    'e4f-igsm-1p2b-smoke-M-ffn_every3-k0-o22-h100x',
    'e4f-igsm-1p2b-smoke-M-spectral_p05-k0-o22-h100x',
}
SMOKE_AUTHORIZATION = 'operator explicitly authorized evaluation attempt 3 after NetworkX 3.4.2 fix'


def process_info(pid, proc_root=Path('/proc')):
    """Read identity twice around cmdline to detect exit/reuse races."""
    directory = Path(proc_root) / str(pid)
    try:
        before = (directory / 'stat').read_text().rsplit(')', 1)[1].split()
        command = [x.decode(errors='replace') for x in (directory / 'cmdline').read_bytes().split(b'\0') if x]
        after = (directory / 'stat').read_text().rsplit(')', 1)[1].split()
        if before[19] != after[19] or after[0] in ('Z', 'X') or not command:
            return None
        return {'pid': int(pid), 'command': command, 'start_ticks': after[19], 'state': after[0]}
    except (OSError, IndexError, ValueError):
        return None


def is_launcher(info, root, chain_paths):
    command = info['command']
    executable = Path(command[0]).name
    if executable in ('bash', 'sh') and len(command) >= 2 and command[1] in map(str, chain_paths):
        return True
    # A worker also receives --campaign, but must never be paused by this guard.
    drivers = {'run_e1.py', 'run_e1_h100x.py'}
    script = next((arg for arg in command[1:] if not arg.startswith('-')), '')
    if not executable.startswith('python') or Path(script).name not in drivers or '--campaign' not in command:
        return False
    try:
        cp = Path(command[command.index('--campaign') + 1]).resolve()
        cp.relative_to(Path(root).resolve() / 'reports' / E4F)
        return True
    except (IndexError, ValueError):
        return False


def safety_check(root, receipt_path=None, proc_root=Path('/proc'), signal_fn=os.kill):
    """Pause project launchers if retention fails; do not signal active workers."""
    root = Path(root)
    sentinel = root / 'reports' / E4F / 'RETENTION_H100X.FAILED.json'
    reasons, chains = [], []
    if sentinel.exists():
        reasons.append({'reason': 'retention fatal sentinel exists', 'path': str(sentinel)})
    if receipt_path:
        try:
            receipt = read(receipt_path)
            for name in ('keep', 'work'):
                expected = receipt['processes'][name]
                actual = process_info(expected['pid'], proc_root)
                if (actual is None or actual['command'] != expected['command']
                        or actual['state'] in ('T', 't')
                        or ('start_ticks' in expected and actual['start_ticks'] != expected['start_ticks'])):
                    reasons.append({'reason': 'retention daemon absent, stopped, or identity changed',
                                    'daemon': name, 'pid': expected['pid'], 'log': expected.get('log')})
            for name, value in receipt['processes'].items():
                if name.endswith('_chain') and len(value.get('command', [])) >= 2:
                    chains.append(value['command'][1])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            reasons.append({'reason': 'cannot verify retention launch receipt', 'error_type': type(exc).__name__})
    if not reasons:
        return None
    paused, errors = [], []
    for directory in Path(proc_root).iterdir():
        if not directory.name.isdigit():
            continue
        info = process_info(directory.name, proc_root)
        if not info or not is_launcher(info, root, chains):
            continue
        again = process_info(info['pid'], proc_root)
        if not again or (again['command'], again['start_ticks']) != (info['command'], info['start_ticks']):
            continue
        try:
            signal_fn(info['pid'], signal.SIGSTOP)
            paused.append(info)
        except ProcessLookupError:
            pass
        except OSError as exc:
            errors.append({'pid': info['pid'], 'error': str(exc)})
    return {'status': 'SAFETY_STOP', 'reasons': reasons, 'paused_launchers': paused,
            'signal_errors': errors, 'workers_left_running': True,
            'checked_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(tmp, path)


def tail(path):
    try:
        return Path(path).read_text(errors='replace').splitlines()[-50:]
    except OSError as exc:
        return [str(exc)]


def failure_detail(status, report, cid):
    stages = status.get('stages', [])
    failed = [s for s in stages if s.get('returncode', 0)]
    stage = failed[-1] if failed else next((s for s in reversed(stages)
                                          if s.get('stage') == status.get('active_stage')), {})
    log = stage.get('log')
    if not log:
        logs = sorted((report / 'workers').glob(cid + '-worker.*.log'))
        log = str(logs[-1]) if logs else ''
    previous = status.get('previous_attempts', [])
    failures = sum(x.get('status') == 'failed' for x in previous) + (status.get('status') == 'failed')
    return {'cell': cid, 'attempt': status.get('attempt'), 'failed_attempts': failures,
            'stage': stage.get('stage') or status.get('active_stage'),
            'returncode': stage.get('returncode'), 'error': status.get('error'),
            'log': log, 'last_50_log_lines': tail(log) if log else [],
            'stop_after_twice': failures >= 2 or (status.get('status') == 'failed'
                                                 and status.get('attempt', 0) >= 2)}


def authorized_smoke_recovery(report, status, cid):
    """Recognize only the documented, successful third attempt of this smoke.

    The immutable registration, bounded authorization, hashed amendment/preflight,
    passing original smoke summary and preserved failure history must all agree.
    This exception cannot authorize formal cells, another smoke or attempt four.
    """
    report = Path(report)
    if (report.parts[-3:] != ('igsm', '1.2b', 'smoke_h100x')
            or status.get('status') != 'complete' or status.get('attempt') != 3
            or status.get('host_class') != 'h100x' or cid not in AUTHORIZED_SMOKE_CELLS):
        return None
    try:
        digest = sha(report / 'CAMPAIGN.json')
        campaign = read(report / 'CAMPAIGN.json')
        receipt_path = report / 'AUTHORIZED_ATTEMPT3.json'
        receipt = read(receipt_path)
        if (digest != AUTHORIZED_SMOKE_CAMPAIGN or status.get('campaign_sha256') != digest
                or campaign.get('phase') != 'SMOKE'
                or {c['id'] for c in campaign['cells']} != AUTHORIZED_SMOKE_CELLS
                or receipt.get('campaign_sha256') != digest or receipt.get('allowed_attempt') != 3
                or set(receipt.get('allowed_cells', [])) != AUTHORIZED_SMOKE_CELLS
                or receipt.get('authorization') != SMOKE_AUTHORIZATION
                or receipt.get('networkx_version') != '3.4.2'):
            return None
        for kind in ('amendment', 'graph_preflight'):
            if sha(receipt[kind + '_path']) != receipt[kind + '_sha256']:
                return None
        graph = read(receipt['graph_preflight_path'])
        expected_panels = {'M': 256, 'G1': 256, 'G2': 576}
        if (graph.get('status') != 'PASS' or graph.get('networkx') != '3.4.2'
                or graph.get('campaign_sha256') != digest or graph.get('limit_rows') != 0
                or graph.get('failures') != []
                or any(graph.get('panels', {}).get(panel) != {
                    'rows': rows, 'stored_numeric_hash_matches': rows, 'builder_pass': rows}
                    for panel, rows in expected_panels.items())):
            return None
        history = status.get('previous_attempts', [])
        if (len(history) != 2 or {old.get('attempt') for old in history} != {1, 2}
                or any(old.get('status') != 'failed' or old.get('campaign_sha256') != digest
                       for old in history)):
            return None
        summary = read(report / 'SMOKE_SUMMARY.json')
        cells = summary.get('cells', [])
        if (summary.get('status') != 'pass' or summary.get('campaign_sha256') != digest
                or summary.get('host_class') != 'h100x'
                or {c['cell'] for c in cells} != AUTHORIZED_SMOKE_CELLS
                or len(cells) != 2 or not all(c.get('ok') is True for c in cells)):
            return None
        return {'path': str(receipt_path), 'sha256': sha(receipt_path),
                'amendment_sha256': receipt['amendment_sha256'],
                'graph_preflight_sha256': receipt['graph_preflight_sha256']}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def inspect(root, task, verify_files=True):
    """Read actual campaigns/status/evaluation/spectra evidence; no writes."""
    root = Path(root)
    base = root / 'reports' / E4F
    result = {'task': task, 'blocks': {}, 'problems': [], 'pending': [], 'failures': [],
              'attempt_exceptions': [], 'status': 'PASS', 'registered': 0,
              'complete': 0, 'final_complete': 0, 'evaluations': 0, 'spectra': 0}
    markers = sorted(str(p) for p in base.glob('*.FAILED'))
    result['failed_markers'] = markers
    if markers:
        result['problems'].append('FAILED marker(s) exist; never clear to bypass')
    for sp in sorted((base / task / '1.2b').glob('smoke_h100x*/workers/*/STATUS.json')):
        try:
            st = read(sp)
            recovery = authorized_smoke_recovery(sp.parents[2], st, sp.parent.name)
            if st.get('status') == 'failed' or (st.get('attempt', 0) > 2 and not recovery):
                result['failures'].append(failure_detail(st, sp.parents[2], sp.parent.name))
                result['problems'].append(f'{sp.parent.name}: host smoke failed or exceeded attempt limit')
            elif recovery:
                result['attempt_exceptions'].append({'cell': sp.parent.name, 'scope': 'smoke',
                    'attempt': st['attempt'], 'authorization': recovery,
                    'previous_attempts': st.get('previous_attempts', [])})
        except (OSError, ValueError, TypeError) as exc:
            result['problems'].append(f'Cannot read host smoke status {sp}: {type(exc).__name__}')
    for block in BLOCKS[task]:
        report = base / task / '1.2b/components' / block
        cp = report / 'CAMPAIGN.json'
        b = {'registered': 0, 'complete': 0, 'final_complete': 0, 'evaluations': 0, 'spectra': 0}
        result['blocks'][block] = b
        if not cp.exists():
            result['pending'].append(f'{block}: campaign not registered')
            continue
        try:
            campaign = read(cp)
            digest = sha(cp)
            cells = campaign['cells']
            identity = {'task': task, 'size': '1.2b', 'stage': 'components', 'block': block}
            if any(campaign.get('e4f', {}).get(k) != v for k, v in identity.items()):
                result['problems'].append(f'{block}: campaign task/size/stage/block identity differs')
            if Path(campaign['report_root']).resolve() != report.resolve():
                result['problems'].append(f'{block}: campaign report_root differs from expected report directory')
            if Path(campaign['eval_root']).resolve() != (report / 'evaluations').resolve():
                result['problems'].append(f'{block}: campaign eval_root differs from expected evaluations directory')
            b['campaign_sha256'] = digest
            b['registered'] = len(cells)
            if len(cells) != 36 or len({c['id'] for c in cells}) != 36:
                result['problems'].append(f'{block}: expected 36 unique cells')
            if set(campaign.get('hosts', {})) != {'h100x'}:
                result['problems'].append(f'{block}: campaign is not exclusively h100x')
            for cell in cells:
                cid = cell['id']
                steps = cell.get('eval_steps', [])
                if len(steps) != 10 or len(set(steps)) != 10 or max(steps, default=0) != 682 or cell['steps'] != 682:
                    result['problems'].append(f'{cid}: registration is not 10 steps ending at 682')
                sp = report / 'workers' / cid / 'STATUS.json'
                st = read(sp) if sp.exists() else {}
                if st.get('status') == 'failed' or st.get('attempt', 0) > 2:
                    result['failures'].append(failure_detail(st, report, cid))
                    result['problems'].append(f'{cid}: failed or exceeded attempt limit')
                if st.get('attempt', 0) > 1:
                    result['attempt_exceptions'].append({'cell': cid, 'attempt': st['attempt'],
                                                          'previous_attempts': st.get('previous_attempts', [])})
                if st.get('status') == 'complete':
                    if st.get('campaign_sha256') != digest:
                        result['problems'].append(f'{cid}: STATUS belongs to different campaign')
                    elif st.get('attempt', 0) < 1 or st.get('host_class') != 'h100x':
                        result['problems'].append(f'{cid}: invalid completed STATUS provenance')
                    else:
                        b['complete'] += 1
                else:
                    result['pending'].append(f'{cid}: status {st.get("status", "not started")}')
                for step in steps:
                    ep = Path(campaign['eval_root']) / cid / f'step{step:04d}/COMPLETE.json'
                    if not ep.exists():
                        result['pending'].append(f'{cid}: evaluation {step} missing')
                        continue
                    ev = read(ep)
                    if (ev.get('status') != 'pass' or ev.get('cell') != cid or ev.get('step') != step
                            or ev.get('campaign_sha256') != digest):
                        result['problems'].append(f'{cid}: evaluation {step} provenance/status differs')
                        continue
                    b['evaluations'] += 1
                    b['final_complete'] += step == 682
                    if verify_files:
                        listed = ev.get('files', [])
                        names = {x['name'] for x in listed}
                        probes = ('M', 'G1', 'G2') if task == 'igsm' else ('M', 'G1', 'G2', 'CF') + (('S',) if step == 682 else ())
                        for probe in probes:
                            if probe + '.jsonl' not in names:
                                result['problems'].append(f'{cid}: step {step} missing registered probe {probe}')
                        for entry in listed:
                            p = ep.parent / entry['name']
                            if not p.is_file() or sha(p) != entry['sha256']:
                                result['problems'].append(f'{cid}: evaluation file changed: {p}')
                spectra = root / 'reports' / (E4F + '_DW_SPECTRA') / task / '1.2b/components' / block / cid
                jp, npz = spectra / 'DW_SPECTRA.json', spectra / 'DW_SIGMA.npz'
                if not jp.exists() or not npz.exists():
                    result['pending'].append(f'{cid}: spectra missing')
                else:
                    rec = read(jp)
                    if (rec.get('campaign_sha256') != digest or rec.get('step') != 682
                            or rec.get('cell', {}).get('id') != cid or rec.get('host_class') != 'h100x'
                            or any(rec.get(k) != v for k, v in identity.items())):
                        result['problems'].append(f'{cid}: spectra provenance differs')
                    elif sha(npz) != rec.get('sigma_file_sha256'):
                        result['problems'].append(f'{cid}: singular-value file hash differs')
                    else:
                        b['spectra'] += 1
        except (OSError, ValueError, KeyError, TypeError) as exc:
            result['problems'].append(f'{block}: {type(exc).__name__}: {exc}')
        for key in ('registered', 'complete', 'final_complete', 'evaluations', 'spectra'):
            result[key] += b[key]
    result['status'] = 'FAIL' if result['problems'] else 'PENDING' if result['pending'] else 'PASS'
    return result


def verify_package(out, name, task):
    out = Path(out)
    zpath = out / (name + '_h100x.zip')
    check = read(out / 'part_h100x_check.json')
    if check.get('units_not_reproduced') != 0 or check.get('scoring_conflicts') != 0:
        raise ValueError('Packager reproduction/scoring checks did not both equal zero')
    for block in BLOCKS[task]:
        key = f'{task}/1.2b/components/{block}'
        block_info = check.get('campaigns', {}).get(key, {})
        if block_info.get('packaged') != 36 or block_info.get('not_complete'):
            raise ValueError(f'Package missing full target block: {key}')
    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
        if bad is not None:
            raise ValueError('ZIP CRC failure: ' + bad)
        names = z.namelist()
        internal = [n for n in names if n.endswith('/tables/RESCORE_CHECK.json')]
        if len(internal) != 1 or json.loads(z.read(internal[0])) != check:
            raise ValueError('ZIP scoring check differs from external packager check')
        manifests = [n for n in names if n.endswith('/MANIFEST.json')]
        if len(manifests) != 1:
            raise ValueError('Missing unique ZIP manifest')
        manifest = json.loads(z.read(manifests[0]))
        prefix = manifests[0].split('/')[0] + '/'
        for row in manifest['files']:
            payload = z.read(prefix + row['path'])
            if len(payload) != row['bytes'] or hashlib.sha256(payload).hexdigest() != row['sha256']:
                raise ValueError('ZIP manifest mismatch: ' + row['path'])
        for block in BLOCKS[task]:
            for probe in ('M', 'G1', 'G2'):
                count = sum(f'/{task}/1.2b/components/{block}/evaluations/' in n
                            and n.endswith(f'/step0682/{probe}.jsonl') for n in names)
                if count != 36:
                    raise ValueError(f'Expected 36 final JSONL files: {block}/{probe}; got {count}')
    return {'path': str(zpath), 'bytes': zpath.stat().st_size, 'sha256': sha(zpath),
            'testzip': None, 'units_not_reproduced': check['units_not_reproduced'],
            'scoring_conflicts': check['scoring_conflicts'], 'cells': check['cells'],
            'evaluation_steps': check['evaluation_steps']}


def verify_spectra_package(path, expected_manifest):
    """Verify every exact spectra payload after ZIP creation, including its CRC."""
    path = Path(path)
    expected = {entry['path']: entry for entry in expected_manifest['files']}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if (len(names) != len(set(names)) or set(names) != set(expected) | {'MANIFEST.json'}
                or archive.testzip() is not None):
            raise ValueError('Spectra ZIP members or CRC differ')
        if json.loads(archive.read('MANIFEST.json')) != expected_manifest:
            raise ValueError('Spectra ZIP manifest differs')
        for name, entry in expected.items():
            payload = archive.read(name)
            if len(payload) != entry['bytes'] or hashlib.sha256(payload).hexdigest() != entry['sha256']:
                raise ValueError('Spectra ZIP payload differs: ' + name)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path), 'testzip': None,
            'cells': expected_manifest['cells'], 'files': len(expected)}


def package_spectra(root, task, out, name):
    """Preserve both spectra artifacts per required cell, without sanitizing bytes.

    This companion is for the private off-host archive. The source component
    packager deliberately excludes singular-value arrays from its public format.
    """
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    destination = out / (name + '_spectra_h100x.zip')
    temporary = destination.with_suffix('.zip.tmp')
    manifest = {'task': task, 'size': '1.2b', 'stage': 'components', 'host_class': 'h100x',
                'cells': 0, 'campaigns': {}, 'files': []}
    try:
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for block in BLOCKS[task]:
                cp = root / 'reports' / E4F / task / '1.2b/components' / block / 'CAMPAIGN.json'
                campaign, digest = read(cp), sha(cp)
                identity = {'task': task, 'size': '1.2b', 'stage': 'components', 'block': block}
                cells = campaign['cells']
                if (any(campaign.get('e4f', {}).get(k) != v for k, v in identity.items())
                        or set(campaign.get('hosts', {})) != {'h100x'}
                        or len(cells) != 36 or len({c['id'] for c in cells}) != 36):
                    raise ValueError('Spectra campaign identity/count differs: ' + block)
                manifest['campaigns'][block] = {'sha256': digest, 'cells': sorted(c['id'] for c in cells)}
                for cell in cells:
                    cid = cell['id']
                    if not cid or Path(cid).name != cid or cid in ('.', '..'):
                        raise ValueError('Unsafe spectra cell name')
                    relative = Path(task) / '1.2b/components' / block / cid
                    directory = root / 'reports' / (E4F + '_DW_SPECTRA') / relative
                    # Read once, check these exact bytes, then package them.
                    metadata = (directory / 'DW_SPECTRA.json').read_bytes()
                    sigma = (directory / 'DW_SIGMA.npz').read_bytes()
                    record = json.loads(metadata)
                    if (record.get('campaign_sha256') != digest or record.get('cell', {}).get('id') != cid
                            or record.get('host_class') != 'h100x' or record.get('step') != 682
                            or any(record.get(k) != v for k, v in identity.items())
                            or hashlib.sha256(sigma).hexdigest() != record.get('sigma_file_sha256')):
                        raise ValueError('Spectra provenance or array hash differs: ' + str(relative))
                    for filename, payload in (('DW_SPECTRA.json', metadata), ('DW_SIGMA.npz', sigma)):
                        arc = (relative / filename).as_posix()
                        archive.writestr(arc, payload)
                        manifest['files'].append({'path': arc, 'bytes': len(payload),
                                                  'sha256': hashlib.sha256(payload).hexdigest()})
                    manifest['cells'] += 1
            archive.writestr('MANIFEST.json', json.dumps(manifest, indent=2) + '\n')
        result = verify_spectra_package(temporary, manifest)
        os.replace(temporary, destination)
        result['path'] = str(destination)
        return result
    finally:
        if temporary.exists():
            temporary.unlink()


def download_readback(url, destination, expected_bytes, expected_sha256, token, *,
                      max_attempts=12, request_get=None, sleep_fn=time.sleep):
    """Resume a pinned artifact after interrupted mirror streams, then verify it.

    A range ignored with HTTP 200 restarts from zero, never appends a second copy.
    Unexpected ranges, sizes, encodings and hashes are integrity failures, not
    retryable transport errors. Exceptions/logs never include URLs or headers.
    """
    import requests
    destination = Path(destination)
    if expected_bytes <= 0 or not re.fullmatch(r'[0-9a-f]{64}', expected_sha256):
        raise ValueError('Invalid archive readback size or SHA256')
    if not 1 <= max_attempts <= 12:
        raise ValueError('Archive readback permits 1 through 12 transport attempts')
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + '.partial')
    if destination.exists():
        if destination.stat().st_size != expected_bytes or sha(destination) != expected_sha256:
            raise ValueError('Existing archive readback differs from expected bytes')
        return destination
    get = request_get or requests.get
    for attempt in range(1, max_attempts + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > expected_bytes:
            raise ValueError('Partial archive readback exceeds expected size')
        if offset == expected_bytes:
            if sha(partial) != expected_sha256:
                raise ValueError('Off-host archive download SHA256 differs')
            os.replace(partial, destination)
            return destination
        headers = {'Authorization': 'Bearer ' + token, 'Accept-Encoding': 'identity'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        retry_reason = 'short stream'
        try:
            with get(url, headers=headers, stream=True, timeout=(20, 30)) as response:
                status = response.status_code
                if status in (408, 429) or 500 <= status < 600:
                    retry_reason = 'HTTP ' + str(status)
                elif status not in (200, 206):
                    raise RuntimeError('Archive readback refused with HTTP ' + str(status))
                else:
                    if response.headers.get('Content-Encoding', 'identity').lower() != 'identity':
                        raise ValueError('Archive readback response uses unexpected encoding')
                    if status == 206:
                        match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',
                                             response.headers.get('Content-Range', ''))
                        if not match:
                            raise ValueError('Archive readback has invalid Content-Range')
                        start, end, total = map(int, match.groups())
                        if start != offset or total != expected_bytes or not start <= end < total:
                            raise ValueError('Archive readback range differs from requested bytes')
                        response_end = end + 1
                    else:
                        # Some mirrors ignore Range; discard partial bytes only
                        # after validating this complete response's metadata.
                        offset, response_end = 0, expected_bytes
                    length = response.headers.get('Content-Length')
                    if length is not None and (not length.isdigit() or
                                               int(length) != response_end - offset):
                        raise ValueError('Archive readback Content-Length differs')
                    started = time.monotonic()
                    with partial.open('ab' if offset else 'wb') as stream:
                        for chunk in response.iter_content(chunk_size=1 << 20):
                            if not chunk:
                                continue
                            if offset + len(chunk) > response_end:
                                raise ValueError('Archive readback body exceeds declared size')
                            stream.write(chunk)
                            offset += len(chunk)
                            if time.monotonic() - started >= 120:
                                retry_reason = 'stream time budget'
                                break
                        stream.flush()
                        os.fsync(stream.fileno())
        except requests.RequestException as exc:
            retry_reason = type(exc).__name__
        # A connection may fail after all bytes were delivered. Hash them before
        # issuing any further request (also handles completion on last attempt).
        got = partial.stat().st_size if partial.exists() else 0
        if got == expected_bytes:
            if sha(partial) != expected_sha256:
                raise ValueError('Off-host archive download SHA256 differs')
            os.replace(partial, destination)
            return destination
        print(json.dumps({'archive_readback': destination.name, 'attempt': attempt,
                          'bytes': got, 'expected_bytes': expected_bytes,
                          'retry_reason': retry_reason}), flush=True)
        if attempt < max_attempts:
            sleep_fn(min(attempt, 5))
    raise RuntimeError('Archive readback transport retries exhausted; partial bytes retained')


def receipt_visibility_ok(receipt):
    return receipt.get('private') is True or (receipt.get('private') is False and receipt.get('visibility') == 'public')


def archive_package(package, repo, out, receipt_name='OFFHOST_RECEIPT.json', visibility='private'):
    """Optional result archive, with independent downloaded-byte verification."""
    if visibility not in ('private', 'public'):
        raise ValueError('Result archive visibility must be private or public')
    from huggingface_hub import HfApi, hf_hub_url
    api = HfApi(token=os.environ.get('HF_TOKEN'))
    if not os.environ.get('HF_TOKEN'):
        raise ValueError('HF_TOKEN must be supplied in the process environment')
    from huggingface_hub.errors import RepositoryNotFoundError
    try:
        info = api.repo_info(repo, repo_type='dataset')
    except RepositoryNotFoundError:
        api.create_repo(repo, repo_type='dataset', private=visibility == 'private', exist_ok=False)
        info = api.repo_info(repo, repo_type='dataset')
    if bool(info.private) != (visibility == 'private'):
        raise ValueError(f'Result archive destination must already be {visibility}')
    p = Path(package['path'])
    if p.stat().st_size != package['bytes'] or sha(p) != package['sha256']:
        raise ValueError('Local package changed before off-host upload')
    commit = api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name, repo_id=repo, repo_type='dataset',
                             commit_message='Archive verified H100X component results')
    if not re.fullmatch(r'[0-9a-f]{40}', commit.oid):
        raise ValueError('Upload did not return an immutable commit revision')
    url = hf_hub_url(repo, p.name, repo_type='dataset', revision=commit.oid, endpoint=api.endpoint)
    remote = download_readback(url, Path(out) / 'archive-readback' / commit.oid / p.name,
                               package['bytes'], package['sha256'], os.environ['HF_TOKEN'])
    receipt = {'repo': repo, 'repo_type': 'dataset', 'private': visibility == 'private',
               'visibility': visibility, 'revision': commit.oid,
               'file': p.name, 'bytes': remote.stat().st_size,
               'sha256': package['sha256'], 'readback_verified': True}
    save(Path(out) / receipt_name, receipt)
    return receipt


def archive_result_packages(result, repo, out, visibility='private'):
    """Archive both result ZIPs; checkpoint coverage is a separate acceptance gate."""
    result['acceptance_complete'] = False
    result['result_archives_verified'] = False
    for key, receipt_key, filename in (
            ('package', 'offhost', 'OFFHOST_RECEIPT.json'),
            ('spectra_package', 'spectra_offhost', 'SPECTRA_OFFHOST_RECEIPT.json')):
        package = result[key]
        receipt = archive_package(package, repo, out, receipt_name=filename, visibility=visibility)
        # Check the persisted receipt too: acceptance survives controller restarts.
        if (read(Path(out) / filename) != receipt or not receipt.get('readback_verified')
                or not receipt_visibility_ok(receipt) or receipt.get('repo') != repo
                or receipt.get('file') != Path(package['path']).name
                or receipt.get('sha256') != package['sha256'] or not receipt.get('revision')):
            raise ValueError('Off-host receipt missing or inconsistent: ' + filename)
        result[receipt_key] = receipt
    result['result_archives_verified'] = True


def checkpoint_archive_status(root, task, checkpoint_out):
    """Read and verify the independent uploader's exact per-task coverage.

    This never starts uploads, touches checkpoints, or signals a GPU process.
    The uploader downloads and hashes manifests and verifies each pinned part's
    LFS size/SHA (or downloaded bytes when no LFS hash exists). Rechecking receipt
    hashes here avoids re-reading all weights on every supervisor/publisher poll.
    """
    expected = 36 * len(BLOCKS[task])
    if checkpoint_out is None:
        return {'status': 'PENDING', 'task': task, 'expected_cells': expected,
                'archived_cells': 0, 'pending': ['checkpoint archive output is not configured'],
                'receipts': []}
    path = Path(__file__).with_name('archive_h100x_checkpoints.py')
    spec = importlib.util.spec_from_file_location('h100x_checkpoint_archive', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    value = module.verify_task_receipt(Path(root), task, Path(checkpoint_out))
    if (value.get('status') not in ('PASS', 'PENDING') or value.get('task') != task
            or value.get('expected_cells') != expected
            or isinstance(value.get('archived_cells'), bool)
            or not isinstance(value.get('archived_cells'), int)
            or not 0 <= value['archived_cells'] <= expected):
        raise ValueError('Checkpoint archive returned inconsistent coverage')
    if value['status'] == 'PASS':
        receipt_path = Path(checkpoint_out) / task / 'CHECKPOINTS_RECEIPT.json'
        persisted = read(receipt_path)
        for key in ('task', 'status', 'archived_cells', 'expected_cells', 'receipts', 'campaigns'):
            if persisted.get(key) != value.get(key):
                raise ValueError('Checkpoint task receipt differs from verified coverage')
        campaigns, cells = {}, set()
        for block in BLOCKS[task]:
            cp = Path(root) / 'reports' / E4F / task / '1.2b/components' / block / 'CAMPAIGN.json'
            campaigns[block] = sha(cp)
            entries = read(cp)['cells']
            if len(entries) != 36 or len({cell['id'] for cell in entries}) != 36:
                raise ValueError('Checkpoint archive requires 36 unique registered cells per block')
            cells.update(cell['id'] for cell in entries)
        entries = value.get('receipts', [])
        if (value['archived_cells'] != expected or value.get('pending')
                or value.get('campaigns') != campaigns or len(cells) != expected
                or len(entries) != expected or {entry.get('cell') for entry in entries} != cells):
            raise ValueError('Checkpoint archive does not cover the exact registered task')
        for entry in entries:
            size = entry.get('unique_checkpoint_bytes')
            if (not isinstance(size, int) or isinstance(size, bool) or size <= 0
                    or any(not isinstance(entry.get(key), str)
                           or not re.fullmatch(r'[0-9a-f]{64}', entry[key])
                           for key in ('receipt_sha256', 'manifest_sha256'))):
                raise ValueError('Checkpoint archive has invalid per-cell evidence')
        value = {**value, 'receipt_path': str(receipt_path), 'receipt_sha256': sha(receipt_path)}
    return value


def checkpoint_acceptance(result, root, task, checkpoint_out):
    """Full acceptance needs both result archives and exact checkpoint coverage."""
    result['acceptance_complete'] = False
    result['checkpoint_archive'] = checkpoint_archive_status(root, task, checkpoint_out)
    result['acceptance_complete'] = (result.get('result_archives_verified') is True
                                     and result['checkpoint_archive']['status'] == 'PASS')
    result['status'] = ('PASS' if result['acceptance_complete']
                        else 'LOCAL_CHECKS_PASS_PENDING_CHECKPOINT_ARCHIVE'
                        if result.get('result_archives_verified') is True
                        else 'LOCAL_CHECKS_PASS_PENDING_PACKAGE_OR_ARCHIVE')
    return result['acceptance_complete']


def check_chain(result, receipt_path, task):
    """An exited chain with unfinished cells is a failure, not endless pending."""
    if not receipt_path:
        return
    record = read(receipt_path)
    expected = record.get('processes', {}).get(task + '_chain') if 'processes' in record else record
    if not expected:
        return
    count = 36 * len(BLOCKS[task])
    if result['complete'] == count and result['evaluations'] == count * 10:
        return
    actual = process_info(expected['pid'])
    if actual is None or actual['command'] != expected['command']:
        result['status'] = 'FAIL'
        result['problems'].append(f'{task}: chain absent or identity changed with unfinished cells')
        result['chain_failure'] = {'pid': expected['pid'], 'log': expected.get('log'),
                                   'last_50_log_lines': tail(expected['log']) if expected.get('log') else []}
        if expected.get('log'):
            chain_log = Path(expected['log']).with_suffix('.log')
            if chain_log.exists():
                result['chain_failure']['chain_log'] = str(chain_log)
                result['chain_failure']['last_50_chain_log_lines'] = tail(chain_log)


def verify_rescore(root, rescore):
    if rescore.get('scoring_conflicts') != 0:
        raise ValueError('VarTrace final rescore reports scoring conflicts')
    campaign = read(Path(root) / 'reports' / E4F / 'vartrace/1.2b/components/k2-o22/CAMPAIGN.json')
    cells = rescore.get('cells', {})
    for cell in campaign['cells']:
        key = f"1.2b/k2-o22/{cell['source']}/{cell['arm']}"
        rec = cells.get(key, {})
        if rec.get('step') != 682:
            raise ValueError('VarTrace final rescore missing expected cell: ' + key)
        for probe in ('M', 'G1', 'G2'):
            expected = campaign['probes'][probe]['rows']
            if expected <= 0 or rec.get(probe + '/LALL', {}).get('n') != expected:
                raise ValueError('VarTrace final rescore differs from registered row count: ' + key + '/' + probe)


def finalize_checkpoint_acceptance(a):
    """Complete a task's acceptance whose successor already launched early.

    Requires the persisted ACCEPTANCE.json to have verified result archives;
    then waits only for exact checkpoint coverage. Never runs GPU work,
    packagers or uploads.
    """
    path = a.out / 'ACCEPTANCE.json'
    with (a.out / 'checkpoint_finalizer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = read(path)
        if result.get('result_archives_verified') is not True or result.get('task') != a.task:
            raise ValueError('Checkpoint finalization requires verified result archives for this task')
        while True:
            try:
                checkpoint_acceptance(result, a.root, a.task, a.checkpoint_out)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                result.update(status='CHECKPOINT_ARCHIVE_INVALID', acceptance_complete=False)
                result['checkpoint_archive_error_type'] = type(exc).__name__
                save(a.out / 'CHECKPOINT_ARCHIVE_FAILURE.json', result)
                save(path, result)
                return 1
            save(path, result)
            coverage = result['checkpoint_archive']
            print(json.dumps({'task': a.task, 'status': result['status'], 'finalizer': True,
                              'checkpoint_archived_cells': coverage['archived_cells'],
                              'checkpoint_expected_cells': coverage['expected_cells']}), flush=True)
            if result['acceptance_complete']:
                return 0
            if not a.wait:
                return 2
            time.sleep(min(60, max(1, a.poll_seconds)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--task', choices=BLOCKS, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--wait', action='store_true')
    ap.add_argument('--poll-seconds', type=float, default=60)
    ap.add_argument('--package', action='store_true')
    ap.add_argument('--packager', type=Path, default=Path(__file__).parents[1] / 'packaging/make_e4f_components_pkg_h100x.py')
    ap.add_argument('--rescorer', type=Path, help='Required for VarTrace acceptance; serving-host final rescorer')
    ap.add_argument('--archive-repo', help='Optional HF dataset for required off-host result copy')
    ap.add_argument('--archive-visibility', choices=('private', 'public'), default='private',
                    help='Required visibility of --archive-repo (public only when operator-authorized)')
    ap.add_argument('--checkpoint-out', type=Path,
                    help='Independent checkpoint uploader work directory; required for full acceptance')
    ap.add_argument('--next-env', type=Path, help='After full acceptance AND verified off-host archive, launch task02 env')
    ap.add_argument('--next-out', type=Path, help='Directory for the VarTrace supervisor after task02 launch')
    ap.add_argument('--launch-receipt', type=Path, help='Launch receipt with exact keep/work daemon PID and argv')
    ap.add_argument('--chain-receipt', type=Path, help='Active chain receipt, defaults to --launch-receipt')
    ap.add_argument('--next-on-result-archive', action='store_true',
                    help='Operator-authorized: launch task02 once task01 local checks and both result archives '
                         'pass; task01 checkpoint coverage is finalized by a separate background process')
    ap.add_argument('--finalize-checkpoint-acceptance', action='store_true',
                    help='Only wait for checkpoint coverage on an existing ACCEPTANCE.json with verified result archives')
    a = ap.parse_args()
    if a.finalize_checkpoint_acceptance:
        if not a.checkpoint_out:
            ap.error('--finalize-checkpoint-acceptance requires --checkpoint-out')
        return finalize_checkpoint_acceptance(a)
    if a.next_on_result_archive and not a.next_env:
        ap.error('--next-on-result-archive requires --next-env')
    if a.archive_repo and not a.checkpoint_out:
        ap.error('--archive-repo requires --checkpoint-out for full acceptance')
    if a.next_env and (not a.launch_receipt or not a.next_out or not a.rescorer
                       or not a.package or not a.archive_repo or not a.checkpoint_out):
        ap.error('--next-env requires --launch-receipt, --next-out, --rescorer, --package, '
                 '--archive-repo and --checkpoint-out for continued supervision')
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            stopped = safety_check(a.root, a.launch_receipt)
            if stopped:
                save(a.out / 'SAFETY_STOP.json', stopped)
                print(json.dumps(stopped), flush=True)
                return 1
            result = inspect(a.root, a.task, verify_files=False)
            check_chain(result, a.chain_receipt or a.launch_receipt, a.task)
            result['checked_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            save(a.out / 'PROGRESS.json', result)
            print(json.dumps({k: result[k] for k in ('task','status','registered','complete','final_complete','evaluations','spectra')}), flush=True)
            if result['status'] == 'FAIL':
                save(a.out / 'FAILURE_REPORT.json', result)
                return 1
            if result['status'] == 'PASS':
                result = inspect(a.root, a.task, verify_files=True)
                if result['status'] != 'PASS':
                    save(a.out / 'FAILURE_REPORT.json', result)
                    return 1
                break
            if not a.wait:
                return 2
            time.sleep(min(60, max(1, a.poll_seconds)))
        if a.task == 'vartrace':
            if not a.rescorer:
                raise ValueError('--rescorer required; valid-derivation rescore is part of acceptance')
            dest = a.out / 'vt_1p2b_final.json'
            with dest.open('w') as f:
                subprocess.run([sys.executable, '-I', str(a.rescorer), str(a.root), '1.2b'], stdout=f, check=True)
            rescore = read(dest)
            verify_rescore(a.root, rescore)
            result['valid_derivation_rescore'] = {'path': str(dest), 'cells': len(rescore['cells']), 'scoring_conflicts': 0}
        result['acceptance_complete'] = False
        if a.package:
            name = f'E4F_{a.task.upper()}_1P2B_{datetime.datetime.now(datetime.timezone.utc):%Y%m%d}'
            with (a.out / 'packager.log').open('w') as f:
                subprocess.run([sys.executable, '-I', '-B', str(a.packager), '--profile', 'h100x', '--sizes', '1.2b',
                                '--out', str(a.out), '--limit-mb', '400', '--name', name], stdout=f, stderr=subprocess.STDOUT, check=True)
            result['package'] = verify_package(a.out, name, a.task)
            result['spectra_package'] = package_spectra(a.root, a.task, a.out, name)
            if a.archive_repo:
                try:
                    archive_result_packages(result, a.archive_repo, a.out, a.archive_visibility)
                except Exception as exc:
                    code = getattr(getattr(exc, 'response', None), 'status_code', None)
                    error = {'status': 'ARCHIVE_FAILED', 'error_type': type(exc).__name__, 'http_status': code,
                             'package': result['package'], 'spectra_package': result['spectra_package'],
                             'acceptance_complete': False}
                    save(a.out / 'ARCHIVE_FAILURE.json', error)
                    raise RuntimeError(f'Off-host archive failed: {type(exc).__name__}; HTTP {code}; local package retained') from None
        # Uploads run in their own bounded daemon. Waiting for transport/retry
        # progress here never interrupts workers or consumes a GPU lock.
        while True:
            try:
                checkpoint_acceptance(result, a.root, a.task, a.checkpoint_out)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                result.update(status='CHECKPOINT_ARCHIVE_INVALID', acceptance_complete=False)
                result['checkpoint_archive_error_type'] = type(exc).__name__
                save(a.out / 'CHECKPOINT_ARCHIVE_FAILURE.json', result)
                save(a.out / 'ACCEPTANCE.json', result)
                return 1
            save(a.out / 'ACCEPTANCE.json', result)
            if result['acceptance_complete']:
                break
            if (a.next_env and a.next_on_result_archive and a.task == 'igsm'
                    and result.get('result_archives_verified') is True
                    and result['checkpoint_archive']['status'] == 'PENDING'):
                # Checkpoint coverage is still required; a finalizer keeps
                # waiting for it while task02 uses the idle GPUs.
                result['task02_launched_before_checkpoint_archive'] = True
                save(a.out / 'ACCEPTANCE.json', result)
                break
            if not a.wait or result.get('result_archives_verified') is not True:
                print(json.dumps(result, indent=2), flush=True)
                return 2
            stopped = safety_check(a.root, a.launch_receipt)
            if stopped:
                save(a.out / 'SAFETY_STOP.json', stopped)
                return 1
            coverage = result['checkpoint_archive']
            print(json.dumps({'task': a.task, 'status': result['status'],
                              'checkpoint_archived_cells': coverage['archived_cells'],
                              'checkpoint_expected_cells': coverage['expected_cells']}), flush=True)
            time.sleep(min(60, max(1, a.poll_seconds)))
        if a.next_env:
            early = (a.next_on_result_archive and result.get('result_archives_verified') is True
                     and result.get('task02_launched_before_checkpoint_archive') is True)
            if a.task != 'igsm' or not (result['acceptance_complete'] or early):
                raise ValueError('Task02 launch requires task01 full acceptance and verified off-host archive')
            markers = list((a.root / 'reports' / E4F).glob('*.FAILED'))
            if markers:
                raise ValueError('FAILED markers appeared before task02 launch')
            stopped = safety_check(a.root, a.launch_receipt)
            if stopped:
                save(a.out / 'SAFETY_STOP.json', stopped)
                return 1
            launch_receipt = a.out / 'TASK02_LAUNCH.json'
            if launch_receipt.exists():
                raise FileExistsError('Task02 launch receipt already exists; inspect before launching again')
            original = read(a.launch_receipt)['processes']['igsm_chain']['command']
            chain = Path(original[1])
            log = a.root / 'reports' / E4F / 'chain_h100x_vartrace_1p2b_k2o22.out'
            command = ['bash', str(chain), str(a.next_env)]
            with log.open('a') as f:
                proc = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                        stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            task02 = {'pid': proc.pid, 'command': command, 'env': str(a.next_env), 'log': str(log),
                      'task01_acceptance': str(a.out / 'ACCEPTANCE.json'),
                      'task01_acceptance_complete_at_launch': result['acceptance_complete']}
            if not result['acceptance_complete']:
                finalizer = [sys.executable, '-I', '-B', str(Path(__file__).resolve()), '--root', str(a.root),
                             '--task', a.task, '--out', str(a.out), '--wait', '--poll-seconds', str(a.poll_seconds),
                             '--checkpoint-out', str(a.checkpoint_out), '--finalize-checkpoint-acceptance']
                with (a.out / 'checkpoint_finalizer.log').open('a') as f:
                    fin = subprocess.Popen(finalizer, stdin=subprocess.DEVNULL, stdout=f,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                task02['task01_checkpoint_finalizer'] = {'pid': fin.pid, 'command': finalizer,
                                                         'log': str(a.out / 'checkpoint_finalizer.log')}
            save(launch_receipt, task02)
            next_command = [sys.executable, '-I', '-B', str(Path(__file__).resolve()), '--root', str(a.root),
                            '--task', 'vartrace', '--out', str(a.next_out), '--wait', '--package',
                            '--poll-seconds', str(a.poll_seconds), '--packager', str(a.packager),
                            '--rescorer', str(a.rescorer), '--launch-receipt', str(a.launch_receipt),
                            '--chain-receipt', str(launch_receipt), '--archive-repo', a.archive_repo,
                            '--archive-visibility', a.archive_visibility,
                            '--checkpoint-out', str(a.checkpoint_out)]
            print(json.dumps({'task01_acceptance': str(a.out / 'ACCEPTANCE.json'),
                              'task02_launched': proc.pid, 'continuing_supervision': 'vartrace'}), flush=True)
            os.execv(sys.executable, next_command)
        print(json.dumps(result, indent=2), flush=True)
        return 0 if result['acceptance_complete'] else 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f'ACCEPTANCE STOP: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1)
