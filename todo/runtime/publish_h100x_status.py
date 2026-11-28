"""Publish sanitized task01/02 progress from a dedicated, publisher-owned checkout.

Default: print one read-only snapshot. --publish enables the explicitly authorized
GitHub main update; --watch polls each minute and publishes changed aggregate state
at most every30minutes, plus terminal state immediately. Only
 todo/H100X_LIVE_STATUS.json is committed. Never changes experiment state, retries
cells, reads process environments, copies logs, or declares task03/04 completed.
"""
import argparse
from collections import Counter
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

TARGET = 'todo/H100X_LIVE_STATUS.json'
E4F = 'RR_E4F_20261121'
BLOCKS = {'igsm': ('k0-o22', 'k2-o22'), 'vartrace': ('k2-o22',)}
EXPECTED = {'igsm': 72, 'vartrace': 36}
ALLOWED_REMOTE = 'git@github.com:WenbinWang12/RebindEval.git'
COMMIT_SUBJECT = 'Update H100X experiment progress'


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def integer(value):
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def sha_value(value):
    return value if isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) else None


def utc(value):
    if not isinstance(value, str):
        return None
    try:
        return datetime.datetime.fromisoformat(value.replace('Z', '+00:00')).isoformat()
    except ValueError:
        return None


def process_matches(entry, *, supervisor=False, root=None):
    """Read argv/stat only; never inspect a process's credential environment."""
    try:
        directory = Path('/proc') / str(entry['pid'])
        before = (directory / 'stat').read_text().rsplit(')', 1)[1].split()
        command = [x.decode() for x in (directory / 'cmdline').read_bytes().split(b'\0') if x]
        after = (directory / 'stat').read_text().rsplit(')', 1)[1].split()
        if (before[19] != after[19] or after[0] in ('Z', 'X', 'T', 't')
                or str(entry.get('start_ticks')) != after[19]):
            return False
        if not supervisor:
            return command == entry['command']
        # The same supervisor intentionally execs from igsm to vartrace.
        script = next((x for x in command[1:] if not x.startswith('-')), '')
        return (Path(script).name == 'h100x_pipeline.py'
                and command[command.index('--task') + 1] in EXPECTED
                and Path(command[command.index('--root') + 1]).resolve() == Path(root).resolve())
    except (OSError, UnicodeError, ValueError, KeyError, IndexError, TypeError):
        return False


def safe_failure(value):
    cid = value.get('cell', '')
    if not isinstance(cid, str) or not re.fullmatch(r'e4f-(?:igsm|vt)-1p2b-[A-Za-z0-9_.-]{1,130}', cid):
        cid = 'redacted-cell'
    stage = value.get('stage') or value.get('active_stage')
    if stage not in ('train', 'evaluate', 'evaluate_s', 'gate'):
        stage = None
    return {'cell': cid, 'attempt': integer(value.get('attempt')), 'stage': stage,
            'returncode': integer(value.get('returncode'))}


def checkpoint_coverage(root, task, checkpoint_out):
    spec = importlib.util.spec_from_file_location('h100x_status_pipeline',
                                                 Path(__file__).with_name('h100x_pipeline.py'))
    pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline)
    return pipeline.checkpoint_archive_status(root, task, checkpoint_out)


def snapshot(root, igsm_out, vartrace_out, launch_receipt, checkpoint_out=None, *, process_check=process_matches):
    root = Path(root)
    errors = []

    def optional(path, label):
        try:
            value = read(path) if Path(path).exists() else {}
            if not isinstance(value, dict):
                raise ValueError('Expected JSON object')
            return value
        except (OSError, ValueError, TypeError):
            errors.append(label + ': unreadable JSON')
            return {}

    launch = optional(launch_receipt, 'launch receipt')
    processes = launch.get('processes', {})
    liveness = {name: process_check(processes.get(name, {}), supervisor=name == 'supervisor', root=root)
                for name in ('keep', 'work', 'supervisor', 'checkpoint_archiver')}
    uploader = optional(Path(checkpoint_out) / 'STATUS.json', 'checkpoint uploader') if checkpoint_out else {}
    uploader_status = uploader.get('status')
    uploader_summary = {
        'status': uploader_status if uploader_status in ('WAITING', 'UPLOADING', 'FAILED', 'COMPLETE')
                  else 'NOT_CONFIGURED' if checkpoint_out is None else 'UNKNOWN',
        'process_alive': liveness['checkpoint_archiver'],
        'verified_bytes': integer(uploader.get('verified_bytes')),
        'total_bytes': integer(uploader.get('total_bytes')),
        'archived_cells_this_scan': integer(uploader.get('archived_cells_this_scan')),
        'unique_checkpoint_bytes_this_scan': integer(uploader.get('unique_checkpoint_bytes_this_scan'))}
    tasks = {}
    for task, out in (('igsm', Path(igsm_out)), ('vartrace', Path(vartrace_out))):
        error_count_before = len(errors)
        count = EXPECTED[task]
        progress = optional(out / 'PROGRESS.json', task + ' progress')
        acceptance_path = out / 'ACCEPTANCE.json'
        acceptance = optional(acceptance_path, task + ' acceptance')
        evidence = acceptance if acceptance.get('acceptance_complete') is True else progress
        task_result = {'expected_cells': count, 'expected_evaluations': count * 10,
                       'acceptance_complete': False,
                       'progress_checked_utc': utc(progress.get('checked_utc')),
                       'counts': {key: integer(evidence.get(key)) or 0 for key in
                                  ('registered', 'complete', 'final_complete', 'evaluations', 'spectra')},
                       'blocks': {}, 'workers': {}, 'attempt_counts': {}, 'failures': [],
                       'package_checks': {'units_not_reproduced': None, 'scoring_conflicts': None},
                       'packages': {}}
        states, stages, attempts = Counter(), Counter(), Counter()
        training_steps, durations = [], {'train': [], 'evaluate': []}
        for block in BLOCKS[task]:
            report = root / 'reports' / E4F / task / '1.2b/components' / block
            cp = report / 'CAMPAIGN.json'
            block_progress = evidence.get('blocks', {}).get(block, {})
            block_result = {key: integer(block_progress.get(key)) or 0 for key in
                            ('registered', 'complete', 'final_complete', 'evaluations', 'spectra')}
            block_result['campaign_sha256'] = digest(cp) if cp.is_file() else None
            registration = optional(cp, task + ' campaign')
            run_dirs = {c['id']: c.get('run_dir') for c in registration.get('cells', [])}
            task_result['blocks'][block] = block_result
            for path in sorted((report / 'workers').glob('*/STATUS.json')):
                status = optional(path, task + ' worker')
                state = status.get('status')
                states[state if state in ('running', 'failed', 'complete', 'deferred') else 'unknown'] += 1
                attempt = integer(status.get('attempt'))
                attempts[str(attempt) if attempt is not None else 'unknown'] += 1
                if state == 'running':
                    stage = status.get('active_stage')
                    stages[stage if stage in ('train', 'evaluate', 'evaluate_s') else 'initializing'] += 1
                    if stage == 'train' and run_dirs.get(path.parent.name):
                        metrics = Path(run_dirs[path.parent.name]) / 'metrics.jsonl'
                        try:
                            with metrics.open('rb') as stream:
                                stream.seek(max(0, metrics.stat().st_size - 65536))
                                lines = stream.read().splitlines()
                            for line in reversed(lines[-2:]):
                                try:
                                    step = integer(json.loads(line).get('step'))
                                    if step is not None:
                                        training_steps.append(step)
                                        break
                                except (ValueError, TypeError):
                                    continue
                        except OSError:
                            pass  # A just-started trainer may not have metrics yet.
                if state == 'complete':
                    for entry in status.get('stages', []):
                        kind, seconds = entry.get('stage'), entry.get('seconds')
                        if (kind in durations and entry.get('returncode') == 0
                                and isinstance(seconds, (int, float)) and not isinstance(seconds, bool)
                                and seconds > 0):
                            durations[kind].append(seconds)
                if state == 'failed':
                    failed = next((x for x in reversed(status.get('stages', [])) if x.get('returncode')), {})
                    task_result['failures'].append(safe_failure({**status, **failed}))
        task_result['workers'] = {'statuses': dict(sorted(states.items())), 'active_stages': dict(sorted(stages.items()))}
        task_result['attempt_counts'] = dict(sorted(attempts.items()))
        task_result['active_training_steps'] = {'observed_cells': len(training_steps),
            'min': min(training_steps) if training_steps else None,
            'max': max(training_steps) if training_steps else None}
        task_result['completed_cell_stage_seconds'] = {kind: {
            'observed_cells': len(values),
            'median': round(statistics.median(values), 3) if values else None}
            for kind, values in durations.items()}
        task_result['documented_smoke_attempt_exceptions'] = sum(
            x.get('scope') == 'smoke' for x in evidence.get('attempt_exceptions', []))
        package_source = acceptance
        archive_failure = optional(out / 'ARCHIVE_FAILURE.json', task + ' archive failure')
        if not acceptance.get('package') and archive_failure.get('package'):
            package_source = archive_failure
        package = package_source.get('package', {})
        task_result['package_checks'] = {key: integer(package.get(key)) for key in
                                         ('units_not_reproduced', 'scoring_conflicts')}
        archive_ok = True
        for key, archive_key, receipt_name in (
                ('package', 'offhost', 'OFFHOST_RECEIPT.json'),
                ('spectra_package', 'spectra_offhost', 'SPECTRA_OFFHOST_RECEIPT.json')):
            pkg = package_source.get(key, {})
            receipt = optional(out / receipt_name, task + ' archive receipt')
            visible_ok = receipt.get('private') is True or (receipt.get('private') is False and receipt.get('visibility') == 'public')
            verified = (visible_ok and receipt.get('readback_verified') is True
                        and sha_value(pkg.get('sha256')) is not None
                        and receipt.get('sha256') == pkg.get('sha256')
                        and isinstance(receipt.get('revision'), str)
                        and re.fullmatch(r'[0-9a-f]{40}', receipt['revision']) is not None
                        and receipt == acceptance.get(archive_key))
            archive_ok &= verified
            task_result['packages'][key] = {'sha256': sha_value(pkg.get('sha256')),
                                            'bytes': integer(pkg.get('bytes')),
                                            'offhost_readback_verified': verified}
        try:
            checkpoints = checkpoint_coverage(root, task, checkpoint_out)
        except (OSError, ValueError, KeyError, TypeError):
            errors.append(task + ': checkpoint archive evidence invalid')
            checkpoints = {'status': 'INVALID', 'archived_cells': 0}
        checkpoint_ok = (checkpoints.get('status') == 'PASS'
                         and checkpoints.get('expected_cells') == count
                         and checkpoints.get('archived_cells') == count
                         and sha_value(checkpoints.get('receipt_sha256')) is not None)
        checkpoint_accepted = checkpoint_ok and acceptance.get('checkpoint_archive') == checkpoints
        task_result['checkpoint_archive'] = {
            'status': checkpoints.get('status') if checkpoint_out else 'NOT_CONFIGURED',
            'expected_cells': count,
            'archived_cells': integer(checkpoints.get('archived_cells')) or 0,
            'unique_checkpoint_bytes': integer(checkpoints.get('unique_checkpoint_bytes')) or 0,
            'receipt_sha256': sha_value(checkpoints.get('receipt_sha256')),
            'offhost_verified': bool(checkpoint_ok),
            'acceptance_receipt_matches': bool(checkpoint_accepted)}
        counts = task_result['counts']
        accepted = (acceptance.get('status') == 'PASS' and acceptance.get('acceptance_complete') is True
                    and counts == {'registered': count, 'complete': count, 'final_complete': count,
                                   'evaluations': count * 10, 'spectra': count}
                    and task_result['package_checks'] == {'units_not_reproduced': 0, 'scoring_conflicts': 0}
                    and archive_ok and checkpoint_accepted)
        if task == 'vartrace':
            valid = acceptance.get('valid_derivation_rescore', {})
            task_result['valid_derivation_scoring_conflicts'] = integer(valid.get('scoring_conflicts'))
            accepted &= valid.get('scoring_conflicts') == 0
        failures = []
        for filename in ('FAILURE_REPORT.json', 'SAFETY_STOP.json', 'ARCHIVE_FAILURE.json',
                         'CHECKPOINT_ARCHIVE_FAILURE.json'):
            fp = out / filename
            # A later successful acceptance can supersede an earlier archive
            # failure after a deliberate controller recovery.
            if fp.exists() and not (accepted and fp.stat().st_mtime_ns <= acceptance_path.stat().st_mtime_ns):
                failures.append(filename)
                detail = optional(fp, task + ' failure evidence')
                for failure in detail.get('failures', []):
                    safe = safe_failure(failure)
                    if safe not in task_result['failures']:
                        task_result['failures'].append(safe)
        task_result['failure_evidence'] = failures
        task_result['acceptance_complete'] = bool(accepted and not failures and not task_result['failures']
                                                  and len(errors) == error_count_before)
        if task_result['acceptance_complete']:
            task_result['status'] = 'ACCEPTED'
            task_result['acceptance_sha256'] = digest(acceptance_path)
        elif failures or task_result['failures'] or progress.get('status') == 'FAIL' or checkpoints.get('status') == 'INVALID':
            task_result['status'] = 'FAILED'
        elif counts['complete'] == count and not checkpoint_accepted:
            task_result['status'] = 'PENDING_CHECKPOINT_ARCHIVE'
        elif counts['registered'] or states:
            task_result['status'] = 'RUNNING' if states.get('running') else 'PENDING_ACCEPTANCE'
        else:
            task_result['status'] = 'NOT_STARTED'
        tasks[task] = task_result
    markers = len(list((root / 'reports' / E4F).glob('*.FAILED')))
    retention_failed = (root / 'reports' / E4F / 'RETENTION_H100X.FAILED.json').exists()
    all_accepted = all(task['acceptance_complete'] for task in tasks.values())
    failed = markers > 0 or retention_failed or any(task['status'] == 'FAILED' for task in tasks.values())
    if tasks['vartrace']['status'] == 'NOT_STARTED' and not tasks['igsm']['acceptance_complete']:
        tasks['vartrace']['status'] = 'WAITING_FOR_TASK01_ACCEPTANCE'
    return {'schema': 'h100x-live-status-v1', 'scope': 'tasks01_and_02', 'host_class': 'h100x',
            'observed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'status': 'FAILED' if failed else 'ACCEPTED' if all_accepted else 'IN_PROGRESS',
            'terminal': bool(failed or all_accepted), 'tasks': tasks, 'processes_alive': liveness,
            'checkpoint_uploader': uploader_summary,
            'failed_marker_count': markers, 'retention_failed': retention_failed,
            'evidence_read_errors': errors,
            'task03': {'status': 'NOT_TRACKED_BY_THIS_PUBLISHER', 'reference': 'todo/TASK03_SELECTOR_PREPARATION.md'},
            'task04': {'status': 'SOURCE_REPORTED_COMPLETE', 'reference': 'todo/README.md',
                       'source_reported_date': '2026-11-27'}}


def comparable(value):
    value = json.loads(json.dumps(value))
    value.pop('observed_utc', None)
    for task in value.get('tasks', {}).values():
        task.pop('progress_checked_utc', None)
    return value


class GitPublicationError(RuntimeError):
    pass


class Publisher:
    """Isolated checkout with ownership proof; rebase only our status commits."""
    def __init__(self, checkout, remote, *, allow_local_remote=False):
        self.checkout = Path(checkout)
        self.remote = remote
        if remote != ALLOWED_REMOTE and not (allow_local_remote and Path(remote).is_absolute()):
            raise GitPublicationError('Only the approved credential-free repository remote is allowed')
        self.env = {k: v for k, v in os.environ.items() if k not in ('HF_TOKEN', 'WANDB_API_KEY')}
        self.env.update(GIT_TERMINAL_PROMPT='0', GIT_AUTHOR_NAME='RebindEval status publisher',
                        GIT_AUTHOR_EMAIL='noreply@users.noreply.github.com',
                        GIT_COMMITTER_NAME='RebindEval status publisher',
                        GIT_COMMITTER_EMAIL='noreply@users.noreply.github.com')

    def git(self, *args, cwd=None, check=True):
        result = subprocess.run(['git', *args], cwd=cwd or self.checkout, env=self.env,
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        if check and result.returncode:
            raise GitPublicationError('git ' + args[0] + ' failed with return code ' + str(result.returncode))
        return result

    def prepare(self):
        if not self.checkout.exists():
            self.checkout.parent.mkdir(parents=True, exist_ok=True)
            self.git('clone', '--single-branch', '--branch', 'main', self.remote, str(self.checkout),
                     cwd=self.checkout.parent)
            (self.checkout / '.git/H100X_PUBLISHER_OWNER.json').write_text(
                json.dumps({'schema': 'h100x-publisher-checkout-v1', 'remote': self.remote}) + '\n')
        marker = self.checkout / '.git/H100X_PUBLISHER_OWNER.json'
        if (not marker.is_file() or read(marker) != {'schema': 'h100x-publisher-checkout-v1', 'remote': self.remote}
                or self.git('remote', 'get-url', 'origin').stdout.strip() != self.remote
                or self.git('branch', '--show-current').stdout.strip() != 'main'):
            raise GitPublicationError('Refusing a checkout not owned by this publisher')
        if self.git('status', '--porcelain').stdout.strip():
            raise GitPublicationError('Publisher checkout has uncommitted changes; inspect without overwriting')

    def synchronize(self):
        self.git('fetch', 'origin', 'main')
        ahead = self.git('rev-list', 'origin/main..HEAD').stdout.split()
        for commit in ahead:
            subject = self.git('show', '-s', '--format=%s', commit).stdout.strip()
            files = self.git('show', '--format=', '--name-only', commit).stdout.splitlines()
            if subject != COMMIT_SUBJECT or set(filter(None, files)) != {TARGET}:
                raise GitPublicationError('Refusing to rebase commits not created by this publisher')
        if ahead:
            result = self.git('rebase', 'origin/main', check=False)
            if result.returncode:
                self.git('rebase', '--abort', check=False)
                raise GitPublicationError('Publisher rebase conflicted; owned commit retained for inspection')
        else:
            self.git('merge', '--ff-only', 'origin/main')

    def publish(self, value):
        self.prepare()
        lock_path = self.checkout / '.git/H100X_PUBLISHER.lock'
        with lock_path.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.synchronize()
            target = self.checkout / TARGET
            old = read(target) if target.exists() else None
            changed = old is None or comparable(old) != comparable(value)
            if changed:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
                self.git('add', '--', TARGET)
                self.git('commit', '-m', COMMIT_SUBJECT, '--', TARGET)
            for attempt in range(3):
                if not self.git('rev-list', 'origin/main..HEAD').stdout.strip():
                    return {'published': False, 'changed': changed}
                if self.git('push', 'origin', 'HEAD:main', check=False).returncode == 0:
                    return {'published': True, 'changed': changed, 'commit': self.git('rev-parse', 'HEAD').stdout.strip()}
                if attempt < 2:
                    self.synchronize()
            raise GitPublicationError('Publisher push failed after three bounded attempts; owned commit retained')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--igsm-out', type=Path, required=True)
    ap.add_argument('--vartrace-out', type=Path, required=True)
    ap.add_argument('--launch-receipt', type=Path, required=True)
    ap.add_argument('--checkpoint-out', type=Path,
                    help='Independent checkpoint uploader work directory; required to verify acceptance')
    ap.add_argument('--checkout', type=Path, help='New dedicated checkout on permanent storage; required with --publish')
    ap.add_argument('--publish', action='store_true')
    ap.add_argument('--watch', action='store_true')
    ap.add_argument('--interval-seconds', type=float, default=1800)
    ap.add_argument('--poll-seconds', type=float, default=60)
    a = ap.parse_args()
    if a.watch and not a.publish:
        ap.error('--watch requires --publish')
    if a.publish and not a.checkout:
        ap.error('--publish requires --checkout')
    if a.publish:
        persistent = Path('/gemini/user/private').resolve()
        if not a.checkout.resolve().is_relative_to(persistent):
            ap.error('publisher checkout must be on /gemini/user/private')
        # Refuse every experiment/source directory even if someone created a
        # misleading marker; root chooses a new isolated results subdirectory.
        for path in (a.root, a.igsm_out, a.vartrace_out, Path(__file__).resolve().parents[2],
                     *((a.checkpoint_out,) if a.checkpoint_out else ())):
            if (a.checkout.resolve().is_relative_to(path.resolve())
                    or path.resolve().is_relative_to(a.checkout.resolve())):
                ap.error('publisher checkout overlaps an experiment or source directory')
    publisher = Publisher(a.checkout, ALLOWED_REMOTE) if a.publish else None
    last_publish, last_state, dead_since, failures = 0.0, None, None, 0
    while True:
        value = snapshot(a.root, a.igsm_out, a.vartrace_out, a.launch_receipt, a.checkpoint_out)
        now = time.monotonic()
        if not value['terminal'] and not value['processes_alive']['supervisor']:
            dead_since = now if dead_since is None else dead_since
            if now - dead_since >= 180:
                value.update(status='SUPERVISOR_STOPPED_WITHOUT_ACCEPTANCE', terminal=True)
        else:
            dead_since = None
        changed = comparable(value) != last_state
        due = last_state is None or value['terminal'] or now - last_publish >= max(60, a.interval_seconds)
        if not publisher:
            print(json.dumps(value, indent=2, sort_keys=True))
            return 0
        if changed and due:
            try:
                result = publisher.publish(value)
                print(json.dumps({'publication': result, 'status': value['status'],
                                  'complete': {k: x['counts']['complete'] for k, x in value['tasks'].items()}}), flush=True)
                last_publish, last_state, failures = now, comparable(value), 0
            except (GitPublicationError, OSError, ValueError, subprocess.SubprocessError) as exc:
                # Never echo Git output or raw exception text (URLs may contain
                # transport/proxy details). The owned checkout retains evidence.
                failures += 1
                print(json.dumps({'publication': 'FAILED', 'error_type': type(exc).__name__,
                                  'consecutive_failures': failures}), flush=True)
                if not a.watch or failures >= 3:
                    return 1
        if value['terminal'] and failures == 0:
            return 0 if value['status'] == 'ACCEPTED' else 2
        if not a.watch:
            return 0
        time.sleep(min(60, max(1, a.poll_seconds)))


if __name__ == '__main__':
    raise SystemExit(main())
