"""Separate H100X orchestration for reviewed 300M iGSM spectral inputs.

Default is a read-only preflight. --execute additionally requires full task01/02
acceptance and a pre-existing amendment. Frozen registrars, trainers, drivers,
gates and S-opfix evaluator execute unchanged. No checkpoint is pruned, no
failure is retried automatically, and at most three extension rounds run.
Missing templates or selection-panel registrations fail before registration.
The corrected task03 requires CPU reproduction of the historical E4S 130M
decision first. This runner verifies that receipt; it never starts a new 130M
grid and cannot create a historical known-answer receipt from summary tables.
"""
import argparse
import ast
import concurrent.futures
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time

E4F = 'RR_E4F_20261121'
LOCK_ROOT = Path('/gemini/user/private/RebindEval-runtime-locks')
PERSISTENT = Path('/gemini/user/private')
CASES = {s + '/' + a for s in ('A', 'M') for a in ('spectral_p05', 'spectral_p1')}


class CommandFailure(RuntimeError):
    def __init__(self, returncode, log):
        self.returncode, self.log = returncode, str(log)
        self.last_50_log_lines = log.read_text(errors='replace').splitlines()[-50:]
        super().__init__(f'Command failed rc={returncode}; log={log}; last50={self.last_50_log_lines}')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(8 << 20), b''):
            h.update(data)
    return h.hexdigest()


def save_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def persistent(path):
    path = Path(path).resolve()
    path.relative_to(PERSISTENT)
    return path


def task_priority(acceptances):
    for task, path, count in zip(('igsm', 'vartrace'), acceptances, (72, 36)):
        if path is None:
            raise ValueError('Task01 and task02 acceptance files are required before GPU work')
        result = read(path)
        if (result.get('task') != task or result.get('status') != 'PASS'
                or result.get('acceptance_complete') is not True
                or result.get('complete') != count or result.get('evaluations') != count * 10
                or result.get('spectra') != count):
            raise ValueError('Prior task has not passed full acceptance: ' + task)
        for key, receipt, filename in (('package', 'offhost', 'OFFHOST_RECEIPT.json'),
                                      ('spectra_package', 'spectra_offhost', 'SPECTRA_OFFHOST_RECEIPT.json')):
            package, remote = result[key], result[receipt]
            # The dated public-archive amendment authorizes this dataset only;
            # receipts issued while an archive was private remain valid.
            visibility_ok = (remote.get('private') is True or
                             (remote.get('private') is False and remote.get('visibility') == 'public'
                              and remote.get('repo') == 'WUrbane/rebindeval-h100x-results-20261128'
                              and remote.get('repo_type') == 'dataset'))
            if (read(Path(path).parent / filename) != remote or not visibility_ok
                    or not remote.get('readback_verified') or not remote.get('revision')
                    or remote.get('sha256') != package['sha256']
                    or remote.get('file') != Path(package['path']).name):
                raise ValueError('Prior task lacks verified off-host result copy: ' + task + '/' + key)


def evaluator_root(path):
    tree = ast.parse(Path(path).read_text())
    for node in tree.body:
        if (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'ROOT' for t in node.targets)
                and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                and node.value.func.id == 'Path' and len(node.value.args) == 1
                and isinstance(node.value.args[0], ast.Constant)):
            return Path(node.value.args[0].value)
    raise ValueError('Cannot verify original S evaluator ROOT')


def historical_check(path, expected_sha256, selector):
    """Verify a separately produced CPU known-answer receipt and its exact inputs.

    The E4S adapter must be implemented against the source's actual format once
    supplied. This consumer deliberately cannot manufacture a PASS receipt.
    """
    path = Path(path)
    if sha(path) != expected_sha256:
        raise ValueError('Historical 130M reproduction receipt hash differs')
    receipt = read(path)
    if (receipt.get('schema') != 'igsm-e4s-130m-known-answer-v1'
            or receipt.get('status') != 'PASS' or receipt.get('task') != 'igsm'
            or receipt.get('size') != '130m' or receipt.get('experiment') != 'E4S'
            or receipt.get('mode') != 'cpu_known_answer' or receipt.get('gpu_attempts') != 0
            or receipt.get('selector_sha256') != sha(selector)):
        raise ValueError('Historical 130M decision was not reproduced by this selector')
    inputs = receipt.get('inputs', [])
    required = {'historical_grid', 'historical_decision', 'historical_scores'}
    if not required <= {entry.get('role') for entry in inputs}:
        raise ValueError('Historical receipt lacks source grid, decision or score evidence')
    evidence = inputs + [receipt['source_receipt'], receipt['adapter'], receipt['result']]
    for entry in evidence:
        if sha(entry['path']) != entry['sha256']:
            raise ValueError('Historical reproduction evidence changed: ' + entry['path'])
    result = read(receipt['result']['path'])
    expected, reproduced = result.get('expected_lrs', {}), result.get('reproduced_lrs', {})
    if (set(expected) != CASES or set(reproduced) != CASES or result.get('mismatches') != []
            or any(isinstance(lr, bool) or not isinstance(lr, (int, float))
                   or not math.isfinite(lr) or lr <= 0 for lr in list(expected.values()) + list(reproduced.values()))
            or expected != reproduced):
        raise ValueError('Historical E4S decision does not match all four reproduced learning rates')
    return {'path': str(path), 'sha256': expected_sha256, 'expected_lrs': expected,
            'reproduced_lrs': reproduced,
            'evidence': [{'path': entry['path'], 'sha256': entry['sha256']} for entry in evidence]}


def preflight(args):
    if args.size not in ('300m', '1.2b'):
        raise ValueError('Corrected task03 permits a new 300M grid only; existing E4S 130M is a CPU check')
    root = persistent(args.root)
    template = read(args.template)  # Never manufacture missing templates.
    if template.get('size') != args.size:
        raise ValueError('Template scale differs')
    panel = template.get('selection_panel')
    if not panel or not panel.get('path') or not panel.get('sha256'):
        raise ValueError('Template lacks reviewed selection_panel; source spectral template/amendment required')
    files = template['code_files'] + template['data_files']
    if not any(e['path'] == panel['path'] and e['sha256'] == panel['sha256'] for e in template['data_files']):
        raise ValueError('Selection panel must be frozen in template data_files')
    for entry in files + [panel]:
        if sha(entry['path']) != entry['sha256']:
            raise ValueError('Frozen input changed: ' + entry['path'])
    if template.get('evaluator') != 'surface_eval_scale_opfix.py':
        raise ValueError('Reviewed main opfix evaluator required')
    if not {'A', 'M'} <= {c['source'] for c in template['cells']}:
        raise ValueError('Both source models are required')
    sources = read(template['source_manifest_path'])['sources']
    for label in ('A', 'M'):
        model = Path(sources[label]['path'])
        if not (model / 'model.safetensors').is_file():
            raise FileNotFoundError(model / 'model.safetensors')
    if sha(args.s_evaluator) != args.s_evaluator_sha256:
        raise ValueError('Original S-opfix evaluator hash differs from source receipt')
    sroot = evaluator_root(args.s_evaluator)
    if not sroot.exists() or sroot.resolve() != root:
        raise ValueError('Original S-opfix ROOT alias unavailable or resolves elsewhere: ' + str(sroot))
    if args.s_evaluator.name != 'eval_s_panel_opfix.py':
        raise ValueError('Explicit original S-opfix evaluator required')
    code = args.code_dir
    scripts = [Path(__file__).resolve(), Path(__file__).with_name('h100x_pipeline.py').resolve(),
               args.registrar, args.s_evaluator, args.selector, args.amendment,
               code / 'run_e1.py', code / 'worker_e1.py', code / 'gate_scale.py',
               code / 'smoke_summary_e1.py', code / 'train_surface.py', code / 'select_lr_scale.py']
    # The driver and worker must use this machine's shared persistent locks.
    for script in (code / 'run_e1.py', code / 'worker_e1.py'):
        if str(LOCK_ROOT) not in script.read_text():
            raise ValueError('Driver/worker do not share H100X persistent GPU locks')
    for path in (args.run_root, args.root, args.template, args.code_dir, args.amendment):
        persistent(path)
    historical = historical_check(args.historical_130m_check, args.historical_130m_check_sha256, args.selector)
    return {'task': 'igsm', 'size': args.size, 'host_class': 'h100x', 'hostname': socket.gethostname(),
            'template': {'path': str(args.template), 'sha256': sha(args.template)},
            'panel': panel, 'historical_130m_check': historical,
            'files': [{'path': str(p), 'sha256': sha(p)} for p in scripts]
                     + [{'path': historical['path'], 'sha256': historical['sha256']}] + historical['evidence'],
            'gpus': args.gpus, 'microbatch': args.microbatch, 'max_extensions': 3,
            'run_root': str(args.run_root), 'checkpoints_retained': True}


def registration_command(args, stage, report, lrs=''):
    command = [args.python, '-I', str(args.registrar), '--design', str(args.root / 'reports' / E4F / 'DESIGN_E4F.json'),
               '--task', 'igsm', '--size', args.size, '--stage', stage, '--block', '0:20261022',
               '--template', str(args.template), '--code-dir', str(args.code_dir), '--report', str(report),
               '--run-root', str(args.run_root), '--host-class', 'h100x', '--hostname', socket.gethostname(),
               '--gpus', ','.join(map(str, args.gpus)), '--python', args.python, '--microbatch', str(args.microbatch)]
    if lrs:
        command += ['--lrs', lrs]
    return command


def extension_points(decision, rounds_used):
    if set(decision.get('decision', {})) != CASES:
        raise ValueError('Decision must describe all four source/arm cases')
    extend = decision.get('extend', {})
    if decision.get('extension_rounds_used') != rounds_used or not set(extend) <= CASES:
        raise ValueError('Decision round/case identity differs')
    if extend != {case: value['extend_lr'] for case, value in decision['decision'].items()
                  if value['status'] == 'extend'}:
        raise ValueError('Extension points disagree with per-case decisions')
    if extend and rounds_used >= 3:
        raise ValueError('Registered maximum of three extension rounds reached')
    if not extend and decision.get('complete') is not True:
        raise ValueError('Selector is incomplete without extension points')
    return ','.join(f'{case}:{float(lr):g}' for case, lr in sorted(extend.items()))


def verify_s_result(campaign_path, cell):
    campaign = read(campaign_path)
    directory = campaign_path.parent / 'S' / cell['id']
    result = read(directory / 'COMPLETE.json')
    records = [json.loads(line) for line in (directory / 'S.jsonl').read_text().splitlines() if line.strip()]
    panel = campaign['selection_panel']
    expected = [json.loads(line) for line in Path(panel['path']).read_text().splitlines() if line.strip()]
    checkpoint = [x for x in read(Path(cell['run_dir']) / 'run_manifest.json')['checkpoint_reports']
                  if x['step'] == cell['steps']]
    if (len(checkpoint) != 1 or result.get('status') != 'pass' or result.get('cell') != cell['id']
            or result.get('panel_sha256') != panel['sha256']
            or result.get('checkpoint_sha256') != checkpoint[0]['sha256']
            or result.get('main_lr') != cell['main_lr'] or result.get('source') != cell['source']
            or len(records) != len(expected) or {r['id'] for r in records} != {r['id'] for r in expected}):
        raise ValueError('S result identity, checkpoint or row coverage differs: ' + cell['id'])
    # Recompute the actual unit-macro score from stored items before selection.
    scores = {}
    for condition in ('namex', 'bothx'):
        units = {}
        for row in records:
            if row['condition'] == condition:
                units.setdefault(row['unit'], []).append(bool(row['official_correct']))
        if not units:
            raise ValueError('S condition has no units: ' + condition)
        scores[condition] = 100 * statistics.mean(statistics.mean(v) for v in units.values())
        if abs(result['select_' + condition] - scores[condition]) > 1e-9:
            raise ValueError('S unit-macro score differs')
    if abs(result['selection_score'] - statistics.mean(scores.values())) > 1e-9:
        raise ValueError('S selection mean differs')
    return result


class Runner:
    def __init__(self, args, provenance):
        self.args, self.provenance = args, provenance
        self.stopped = threading.Event()
        self.base = args.root / 'reports' / E4F / 'igsm' / args.size
        spec = importlib.util.spec_from_file_location('acceptance_guard', Path(__file__).with_name('h100x_pipeline.py'))
        self.guard = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.guard)

    def safety(self):
        if self.stopped.is_set():
            raise RuntimeError('A selection lane failed; no further cells may start')
        markers = list((self.args.root / 'reports' / E4F).glob('*.FAILED'))
        if markers:
            raise RuntimeError('Existing FAILED marker(s): ' + ', '.join(map(str, markers)))
        stopped = self.guard.safety_check(self.args.root, self.args.launch_receipt)
        if stopped:
            raise RuntimeError('Retention supervisor safety stop: ' + json.dumps(stopped))
        for entry in self.provenance['files']:
            if sha(entry['path']) != entry['sha256']:
                raise ValueError('Orchestration evidence changed: ' + entry['path'])

    def command(self, command, log, env=None):
        self.safety()
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('x') as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env,
                                       stdin=subprocess.DEVNULL, cwd=self.args.code_dir)
            if str(self.args.code_dir / 'run_e1.py') in command:
                while process.poll() is None:
                    try:
                        self.safety()
                    except Exception:
                        # Stop further launches; running workers keep their own
                        # persistent GPU locks and may finish normally.
                        os.kill(process.pid, signal.SIGSTOP)
                        raise
                    time.sleep(10)
            rc = process.wait()
        if rc:
            raise CommandFailure(rc, log)

    def campaign(self, stage, folder, lrs=''):
        report = self.base / folder / 'k0-o22' if stage != 'smoke' else self.base / 'smoke_h100x'
        cp = report / 'CAMPAIGN.json'
        if not cp.exists():
            if report.exists():
                raise FileExistsError('Report exists without campaign; inspect: ' + str(report))
            self.command(registration_command(self.args, stage, report, lrs), self.base / f'{folder}_registration.log')
        campaign = read(cp)
        if (campaign['e4f']['template_campaign']['sha256'] != self.provenance['template']['sha256']
                or campaign['e4f']['task'] != 'igsm' or campaign['e4f']['size'] != self.args.size
                or campaign['e4f']['stage'] != stage or campaign['e4f']['block'] != 'k0-o22'
                or set(campaign['hosts']) != {'h100x'}
                or campaign['hosts']['h100x']['hostname'] != socket.gethostname()
                or Path(campaign['report_root']).resolve() != report.resolve()
                or Path(campaign['run_root']).resolve() != self.args.run_root.resolve()):
            raise ValueError('Existing registration differs; no automatic re-registration')
        for entry in campaign['code_files'] + campaign['data_files']:
            if sha(entry['path']) != entry['sha256']:
                raise ValueError('Registered input changed: ' + entry['path'])
        points = {(c['source'] + '/' + c['arm'], c['main_lr']) for c in campaign['cells']}
        expected = {(case, float(lr)) for case, lr in (item.split(':') for item in lrs.split(','))} if lrs else None
        if ((expected is not None and points != expected)
                or (not lrs and len(campaign['cells']) != (2 if stage == 'smoke' else 16))):
            raise ValueError('Registered grid does not match requested points')
        states = [report / 'workers' / c['id'] / 'STATUS.json' for c in campaign['cells']]
        if all(p.exists() and read(p).get('status') == 'complete' for p in states):
            return cp
        if any(p.exists() for p in states):
            raise ValueError('Partial/failed campaign needs review; no automatic attempt reset or retry')
        self.command([self.args.python, str(self.args.code_dir / 'gate_scale.py'), '--campaign', str(cp),
                      '--smoke-root', str(self.base)], report / 'gate_h100x.log')
        self.command([self.args.python, str(self.args.code_dir / 'run_e1.py'), '--campaign', str(cp),
                      '--campaign-sha256', sha(cp), '--host-class', 'h100x'], report / 'driver_h100x.log')
        return cp

    def smoke(self):
        trainer = sha(self.args.code_dir / 'train_surface.py')
        for path in self.base.glob('smoke*/SMOKE_SUMMARY.json'):
            result = read(path)
            if result.get('status') == 'pass' and result.get('host_class') == 'h100x' and result.get('trainer_sha256') == trainer:
                return
        cp = self.campaign('smoke', 'smoke')
        self.command([self.args.python, str(self.args.code_dir / 'smoke_summary_e1.py'), '--campaign', str(cp)],
                     cp.parent / 'summary_h100x.log')
        if read(cp.parent / 'SMOKE_SUMMARY.json').get('status') != 'pass':
            raise ValueError('Original smoke summary did not pass')

    def s_cell(self, cp, cell):
        output = cp.parent / 'S' / cell['id']
        if (output / 'COMPLETE.json').exists():
            verify_s_result(cp, cell)
            receipt = read(output / 'STATUS.attempt1.json')
            if receipt.get('status') != 'complete' or receipt.get('campaign_sha256') != sha(cp):
                raise ValueError('Existing S output lacks matching completed orchestration receipt')
            return
        campaign = read(cp)
        panel = campaign['selection_panel']
        output.mkdir(parents=True, exist_ok=True)
        if list(output.glob('STATUS.attempt*.json')):
            raise ValueError('S attempt exists without complete result; inspect before any retry: ' + cell['id'])
        checkpoint = Path(cell['run_dir']) / f"checkpoint-{cell['steps']:04d}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError('Final checkpoint must be retained for S: ' + str(checkpoint))
        while True:
            self.safety()
            for gpu in self.args.gpus:
                with (LOCK_ROOT / f'rr_surface_gpu{gpu}.lock').open('a') as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    usage = int(subprocess.check_output(['nvidia-smi', f'--id={gpu}', '--query-gpu=memory.used',
                                                        '--format=csv,noheader,nounits'], text=True).strip())
                    if usage >= 1024:
                        continue
                    started = time.time()
                    record = {'cell': cell['id'], 'attempt': 1, 'stage': 'S', 'gpu': gpu,
                              'campaign_sha256': sha(cp), 'started': started, 'status': 'running'}
                    status = output / 'STATUS.attempt1.json'
                    save_new(status, record)
                    env = os.environ.copy()
                    env.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                               WANDB_MODE='offline', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                               CUBLAS_WORKSPACE_CONFIG=':4096:8', TOKENIZERS_PARALLELISM='false')
                    command = [self.args.python, '-I', str(self.args.s_evaluator), '--campaign', str(cp), '--cell', cell['id'],
                               '--panel', panel['path'], '--panel-sha256', panel['sha256'], '--out', str(cp.parent / 'S')]
                    try:
                        self.command(command, output / 'evaluate.attempt1.log', env)
                        record['returncode'] = 0
                        result = verify_s_result(cp, cell)
                        record.update(status='complete', returncode=0, finished=time.time(), seconds=time.time() - started,
                                      selection_score=result['selection_score'], files={p.name: sha(p) for p in
                                      (output / 'S.jsonl', output / 'COMPLETE.json')})
                    except Exception as exc:
                        self.stopped.set()
                        record.update(status='failed', finished=time.time(), error=str(exc),
                                      returncode=getattr(exc, 'returncode', record.get('returncode')),
                                      last_50_log_lines=getattr(exc, 'last_50_log_lines', []))
                        raise
                    finally:
                        status.write_text(json.dumps(record, indent=2) + '\n')
                    return
            time.sleep(10)

    def score(self, cp):
        campaign, digest = read(cp), sha(cp)
        for cell in campaign['cells']:
            status = read(cp.parent / 'workers' / cell['id'] / 'STATUS.json')
            if status.get('status') != 'complete' or status.get('campaign_sha256') != digest or status.get('attempt', 0) not in (1, 2):
                raise ValueError('Grid training/evaluation incomplete: ' + cell['id'])
            for step in cell['eval_steps']:
                result = read(Path(campaign['eval_root']) / cell['id'] / f'step{step:04d}' / 'COMPLETE.json')
                if result.get('status') != 'pass' or result.get('campaign_sha256') != digest:
                    raise ValueError('Grid evaluation incomplete or changed')
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.args.gpus)) as pool:
            jobs = [pool.submit(self.s_cell, cp, cell) for cell in campaign['cells']]
            for job in jobs:
                job.result()

    def run(self):
        self.smoke()
        campaigns, costs = [], []
        for round_no in range(4):
            folder = 'spectral_lr' if round_no == 0 else f'spectral_lr_x{round_no}'
            cp = self.campaign('spectral_lr', folder, '' if round_no == 0 else points)
            self.score(cp)
            campaigns.append(cp)
            decision_path = self.base / f'E4F_SPECTRAL_LR_DECISION.round{round_no}.json'
            command = [self.args.python, '-I', str(self.args.selector), '--task', 'igsm', '--code-dir', str(self.args.code_dir),
                       '--out', str(decision_path), '--max-extensions', '3']
            for path in campaigns:
                command += ['--campaign', str(path)]
            if not decision_path.exists():
                self.command(command, self.base / f'select_round{round_no}.log')
            decision = read(decision_path)
            if ((decision.get('task'), decision.get('size'), decision.get('block')) != ('igsm', self.args.size, 'k0-o22')
                    or [c['sha256'] for c in decision.get('campaigns', [])] != [sha(c) for c in campaigns]):
                raise ValueError('Decision does not match this grid and its extension campaigns')
            points = extension_points(decision, round_no)
            if not points:
                break
        for cp in campaigns:
            for cell in read(cp)['cells']:
                status = read(cp.parent / 'workers' / cell['id'] / 'STATUS.json')
                selection = read(cp.parent / 'S' / cell['id'] / 'STATUS.attempt1.json')
                costs.append({'cell': cell['id'], 'arm': cell['arm'], 'source': cell['source'],
                              'train_seconds': sum(s['seconds'] for s in status['stages'] if s['stage'] == 'train'),
                              'evaluate_seconds': sum(s['seconds'] for s in status['stages'] if s['stage'] == 'evaluate'),
                              'selection_seconds': selection['seconds']})
        final = self.base / 'E4F_SPECTRAL_LR_DECISION.json'
        if final.exists() and read(final) != decision:
            raise ValueError('Existing final decision differs; preserve it and inspect')
        if not final.exists():
            save_new(final, decision)
        report = {'status': 'GRID_COMPLETE', 'size': self.args.size, 'task': 'igsm',
                  'campaigns': [{'path': str(cp), 'sha256': sha(cp)} for cp in campaigns],
                  'decision_sha256': sha(final), 'final_cases': [k for k, v in decision['decision'].items() if v['final']],
                  'case_status': {k: v['status'] for k, v in decision['decision'].items()}, 'cell_costs': costs,
                  'packaged': False, 'larger_scales_registered': False}
        save_new(self.base / 'H100X_SPECTRAL_GRID_REPORT.json', report)
        save_new(self.base / 'E4F_SPECTRAL_LR_DECISION.FINAL', {'decision_sha256': sha(final), 'grid_report': report})
        print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'template', 'code-dir', 'run-root', 'registrar', 's-evaluator', 'selector', 'amendment'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--s-evaluator-sha256', required=True)
    parser.add_argument('--size', choices=('300m','1.2b'), required=True)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--microbatch', type=int, required=True)
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--task01-acceptance', type=Path)
    parser.add_argument('--task02-acceptance', type=Path)
    parser.add_argument('--launch-receipt', type=Path)
    parser.add_argument('--historical-130m-check', type=Path, required=True,
                        help='CPU known-answer reproduction receipt from actual historical E4S inputs')
    parser.add_argument('--historical-130m-check-sha256', required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    args.gpus = [int(gpu) for gpu in args.gpus.split(',')]
    if not args.gpus or len(set(args.gpus)) != len(args.gpus) or any(g < 0 or g > 7 for g in args.gpus) or args.microbatch <= 0:
        parser.error('Use distinct H100X GPUs0..7 and a positive microbatch')
    provenance = preflight(args)
    if not args.execute:
        print(json.dumps({'status': 'PREFLIGHT_ONLY', **provenance}, indent=2))
        return
    task_priority((args.task01_acceptance, args.task02_acceptance))
    if not args.launch_receipt:
        parser.error('--execute requires current retention --launch-receipt')
    LOCK_ROOT.mkdir(parents=True, exist_ok=True)
    with (LOCK_ROOT / 'igsm_spectral_orchestration.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner = Runner(args, provenance)
        runner.safety()
        args.run_root.mkdir(parents=True, exist_ok=True)
        save_new(runner.base / 'H100X_SPECTRAL_ORCHESTRATION.json', provenance)
        try:
            runner.run()
        except Exception as exc:
            failed_cells = []
            for path in runner.base.rglob('STATUS*.json'):
                try:
                    status = read(path)
                    if status.get('status') != 'failed':
                        continue
                    if status.get('stage') == 'S':
                        failed_cells.append(status)
                    elif path.name == 'STATUS.json' and path.parents[1].name == 'workers':
                        failed_cells.append(runner.guard.failure_detail(status, path.parents[2], path.parent.name))
                except (OSError, ValueError, KeyError):
                    failed_cells.append({'unreadable_status': str(path)})
            save_new(args.root / 'reports' / E4F / f'chain_h100x_igsm_{args.size}_spectral.FAILED',
                     {'error': str(exc), 'time': time.time(), 'no_automatic_retry': True,
                      'failed_cells': failed_cells})
            raise


if __name__ == '__main__':
    main()
