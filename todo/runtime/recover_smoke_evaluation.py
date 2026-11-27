"""One bounded evaluation recovery, preserving campaign, training and failed-attempt evidence."""
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path('/gemini/user/private/RebindEval-frozen/project')
REPORT = ROOT / 'reports/RR_E4F_20261121/igsm/1.2b/smoke_h100x'
CAMPAIGN = REPORT / 'CAMPAIGN.json'
CODE = ROOT / 'scripts/rr_e4f_igsm_h100x_20261127'
PYTHON = '/gemini/user/private/RebindEval-assets/envs/rebind-h100x/bin/python'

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
        assert old['attempt'] == 1 and old['status'] == 'failed', 'Only one recovery allowed'
        usage = int(subprocess.check_output(['nvidia-smi', f'--id={gpu}', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
        assert usage < 1024, 'GPU occupied; do not attempt'
        backup = folder / 'STATUS.before_runtime_recovery.json'
        with backup.open('x') as f:
            json.dump(old, f, indent=2)
        log = folder / 'evaluate.attempt2.log'
        state = dict(old)
        state.update(status='running', attempt=2, host=socket.gethostname(), gpu=gpu, pid=os.getpid(), started=time.time(), active_stage='evaluate', recovery='evaluation only; same frozen campaign; original training retained')
        state['previous_attempts'] = old.get('previous_attempts', []) + [old]
        state['stages'] = [{'stage':'train','returncode':0,'seconds':0,'reused_complete_training':True}]
        save(status, state)
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='offline', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false', TMPDIR=str(ROOT/'tmp/rr_surface_v4'))
        command = [PYTHON, str(CODE/campaign['evaluator']), '--campaign', str(CAMPAIGN), '--cell', cell['id'], '--steps', ','.join(map(str, cell['eval_steps'])), '--limit-rows', '8']
        start = time.time()
        with log.open('x') as stream:
            proc = subprocess.Popen(command, cwd=CODE, env=env, stdout=stream, stderr=subprocess.STDOUT)
            state['child_pid'] = proc.pid
            save(status, state)
            rc = proc.wait()
        state['stages'].append({'stage':'evaluate','returncode':rc,'seconds':time.time()-start,'log':str(log),'log_sha256':sha(log)})
        state.update(status='complete' if rc == 0 else 'failed', active_stage=None, finished=time.time())
        if rc:
            state['error'] = f'Evaluation recovery failed with return code {rc}; no third attempt'
        else:
            state.pop('error', None)
        save(status, state)
        return {'cell':cell['id'],'returncode':rc,'log':str(log),'last_50_log_lines':log.read_text().splitlines()[-50:] if rc else []}

if __name__ == '__main__':
    campaign = json.loads(CAMPAIGN.read_text())
    for entry in campaign['code_files'] + campaign['data_files']:
        assert sha(entry['path']) == entry['sha256'], entry['path']
    assert len(campaign['cells']) == 2
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run, cell, gpu, campaign) for gpu, cell in enumerate(campaign['cells'])]
        results = [job.result() for job in jobs]
    save(REPORT/'EVALUATION_RECOVERY_RESULT.json', {'campaign_sha256':sha(CAMPAIGN),'results':results,'weights_retained':True,'smoke_acceptance_pending':True})
    print(json.dumps(results, indent=2))
    sys.exit(1 if any(x['returncode'] for x in results) else 0)
