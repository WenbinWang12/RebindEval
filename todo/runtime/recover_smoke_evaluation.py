"""One bounded evaluation recovery, preserving campaign, training and failed-attempt evidence."""
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

ROOT = Path('/gemini/user/private/RebindEval-frozen/project')
REPORT = ROOT / 'reports/RR_E4F_20261121/igsm/1.2b/smoke_h100x'
CAMPAIGN = REPORT / 'CAMPAIGN.json'
CODE = ROOT / 'scripts/rr_e4f_igsm_h100x_20261127'
PYTHON = '/gemini/user/private/RebindEval-assets/envs/rebind-h100x/bin/python'
ARCHIVE = Path('/gemini/user/private/RebindEval-results/smoke_recovery_attempt3')
ATTEMPT = 3

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

def save(path, data):
    tmp = path.with_suffix('.recovery.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(tmp, path)

def run(cell, gpu, campaign):
    folder = REPORT / 'workers' / cell['id']
    status = folder / 'STATUS.json'
    with (folder / 'worker.lock').open('a') as worker_lock, Path(f'/gemini/user/private/RebindEval-runtime-locks/rr_surface_gpu{gpu}.lock').open('a') as gpu_lock:
        for lock in (worker_lock, gpu_lock):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = json.loads(status.read_text())
        assert old['attempt'] == 2 and old['status'] == 'failed', 'Only authorized attempt 3 allowed'
        usage = int(subprocess.check_output(['nvidia-smi', f'--id={gpu}', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
        assert usage < 1024, 'GPU occupied; do not attempt'
        backup = folder / 'STATUS.before_networkx_recovery.json'
        with backup.open('x') as f:
            json.dump(old, f, indent=2)
        log = folder / 'evaluate.attempt3.log'
        state = dict(old)
        state.update(status='running', attempt=ATTEMPT, host=socket.gethostname(), gpu=gpu, pid=os.getpid(), started=time.time(), active_stage='evaluate', recovery='operator authorized attempt 3 after NetworkX 3.4.2 fix; same frozen campaign; original training retained')
        state['previous_attempts'] = old.get('previous_attempts', []) + [old]
        state['stages'] = [{'stage':'train','returncode':0,'seconds':0,'reused_complete_training':True}]
        save(status, state)
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='offline', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false', TMPDIR=str(ROOT/'tmp/rr_surface_v4'))
        command = [PYTHON, str(CODE/campaign['evaluator']), '--campaign', str(CAMPAIGN), '--cell', cell['id'], '--steps', ','.join(map(str, cell['eval_steps'])), '--limit-rows', '8', '--delete-weights']
        start = time.time()
        with log.open('x') as stream:
            proc = subprocess.Popen(command, cwd=CODE, env=env, stdout=stream, stderr=subprocess.STDOUT)
            state['child_pid'] = proc.pid
            save(status, state)
            rc = proc.wait()
        state['stages'].append({'stage':'evaluate','returncode':rc,'seconds':time.time()-start,'log':str(log),'log_sha256':sha(log)})
        state.update(status='complete' if rc == 0 else 'failed', active_stage=None, finished=time.time())
        if rc:
            state['error'] = f'Evaluation recovery failed with return code {rc}; inspect before further action'
        else:
            state.pop('error', None)
        save(status, state)
        return {'cell':cell['id'],'returncode':rc,'log':str(log),'last_50_log_lines':log.read_text().splitlines()[-50:] if rc else []}

if __name__ == '__main__':
    import networkx
    assert networkx.__version__ == '3.4.2'
    campaign = json.loads(CAMPAIGN.read_text())
    authorization = json.loads((REPORT/'AUTHORIZED_ATTEMPT3.json').read_text())
    assert authorization['campaign_sha256'] == sha(CAMPAIGN)
    assert authorization['allowed_attempt'] == ATTEMPT
    assert set(authorization['allowed_cells']) == {c['id'] for c in campaign['cells']}
    for name in ('amendment', 'graph_preflight'):
        assert sha(authorization[f'{name}_path']) == authorization[f'{name}_sha256']
    for entry in campaign['code_files'] + campaign['data_files']:
        assert sha(entry['path']) == entry['sha256'], entry['path']
    assert len(campaign['cells']) == 2
    ARCHIVE.mkdir(parents=True, exist_ok=False)
    shutil.copytree(REPORT, ARCHIVE/'report_before_attempt3')
    preserved = []
    for cell in campaign['cells']:
        for step in cell['eval_steps']:
            source = Path(cell['run_dir'])/f'weights-{step:04d}.pt'
            target = ARCHIVE/'weights'/cell['id']/source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            before = sha(source)
            shutil.copyfile(source, target)
            assert sha(target) == before
            preserved.append({'source':str(source),'preserved':str(target),'bytes':target.stat().st_size,'sha256':before})
    save(ARCHIVE/'PRESERVED_WEIGHTS.json', {'campaign_sha256':sha(CAMPAIGN),'files':preserved})
    print('All four smoke weights copied and SHA256 verified before evaluation', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run, cell, gpu, campaign) for gpu, cell in enumerate(campaign['cells'])]
        results = [job.result() for job in jobs]
    save(REPORT/'EVALUATION_RECOVERY_ATTEMPT3_RESULT.json', {'campaign_sha256':sha(CAMPAIGN),'attempt':ATTEMPT,'results':results,'weights_retained':True,'preservation_receipt':str(ARCHIVE/'PRESERVED_WEIGHTS.json'),'smoke_acceptance_pending':True})
    print(json.dumps(results, indent=2))
    sys.exit(1 if any(x['returncode'] for x in results) else 0)
