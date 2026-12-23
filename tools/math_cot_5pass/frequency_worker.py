"""One queue per frozen protocol, shared by idle OSU cards or allocated Linux workers."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import shutil
import socket
import time

if __package__:
    from . import frequency_design as fd
else:
    import frequency_design as fd


def read(p):
    return json.loads(p.read_bytes())


def write(p,record):
    tmp = p.with_name(f'.{p.name}.{socket.gethostname()}.{os.getpid()}.partial')
    tmp.write_bytes(fd.packed(record)+b'\n')
    tmp.replace(p)


@contextmanager
def coordinate(root):
    # An empty lock directory avoids deferred NFS deletion of open metadata files.
    lock = root/'.frequency.lock'
    start = time.monotonic()
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if time.monotonic()-start > 600:
                raise TimeoutError('Inspect queue lock and active workers')
            time.sleep(random.uniform(.25, .9))
    try:
        yield
    finally:
        lock.rmdir()


def initialize(root):
    for name in ('runs','logs'):
        (root/name).mkdir(exist_ok=True)
    expected = fd.protocol(root/'data')
    with coordinate(root):
        path = root/'protocol.json'
        if path.exists():
            fd.require(read(path)==expected, 'Protocol or source changed')
        else:
            fd.require(not any((root/'runs').iterdir()),'Unregistered runs')
            write(path,expected)
    return expected


def status(root):
    counts = {}
    for job in fd.JOBS:
        p = root/'runs'/job['name']
        state = next((k for k in ('FAILED','COMPLETE') if (p/(k+'.json')).exists()),
                     'claimed' if p.exists() else 'waiting')
        counts[state] = counts.get(state,0)+1
        if state in ('claimed','FAILED'):
            log = p/'metrics.jsonl'
            print(job['name'],state,len(log.read_bytes().splitlines()) if log.exists() else 0)
    print(counts,{k:(root/k).exists() for k in ('PAUSE','STOP','DONE.json')})


def advance(root,kind=None,gpu=None):
    with coordinate(root):
        if any((root/k).exists() for k in ('PAUSE','STOP','DONE.json')):
            return
        pending = []
        for job in fd.JOBS:
            folder = root/'runs'/job['name']
            if (folder/'FAILED.json').exists():
                (root/'PAUSE').touch()
                return
            if not (folder/'COMPLETE.json').exists():
                pending.append(job)
        if not pending:
            try:
                if __package__:
                    from .frequency_report import report
                else:
                    from frequency_report import report
                report(root)
                fd.require(all((root/('frequency_report.'+ext)).stat().st_size for ext in ('json','md')),
                           'Missing report')
                write(root/'DONE.json',dict(time=time.time(),jobs=len(fd.JOBS),
                                           report_sha256=fd.digest(root/'frequency_report.json')))
            except Exception:
                (root/'PAUSE').touch()
                raise
            return
        if not kind or shutil.disk_usage(root).free < 4*(1<<30):
            return
        for job in pending:
            folder = root/'runs'/job['name']
            if folder.exists():
                continue
            binding = root/f"device_{job['seed']}.json"
            if binding.exists() and read(binding)['gpu']!=kind:
                continue
            if not binding.exists():
                write(binding,dict(gpu=kind))
            folder.mkdir()
            write(folder/'claim.json',dict(job=job,host=socket.gethostname(),gpu=gpu,
                  pid=os.getpid(),gpu_type=kind,time=time.time()))
            return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--model',type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ('init','status','allocated'):
        action.add_argument('--'+name,action='store_true')
    action.add_argument('--idle-gpu',type=int)
    a = parser.parse_args()
    a.root = a.root.resolve()
    if a.status:
        return status(a.root)
    spec = initialize(a.root)
    if a.init:
        print('Verified',len(spec['jobs']),'jobs',spec['content_sha256'])
        return
    if not a.model or (a.model/'REVISION').read_text().strip()!=fd.REVISION:
        parser.error('Pass the frozen SmolLM3-3B-Base snapshot')
    a.model = a.model.resolve()
    fd.mathdata.verified(a.model/'tokenizer.json')
    for k,v in dict(OMP_NUM_THREADS='4',RAYON_NUM_THREADS='4',HF_HUB_OFFLINE='1',
                    PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True').items():
        os.environ.setdefault(k,v)
    a.microbatch,a.eval_batch_size = 8,64
    import worker
    advance(a.root)
    worker.watch(a,claim=advance,script='frequency_train.py',
                 all_claimed=lambda root:all((root/'runs'/j['name']).exists() for j in fd.JOBS))


if __name__=='__main__':
    main()
