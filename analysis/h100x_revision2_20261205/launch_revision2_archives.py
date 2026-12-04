from pathlib import Path
import json,subprocess,sys,os,datetime,hashlib
B=Path('/gemini/user/private');G=B/'RebindEval';PY=sys.executable
sys.path.insert(0,str(B/'RebindEval-results/prelaunch_20261130'));from session_auth import get_token
env=os.environ.copy();env['HF_TOKEN']=get_token();env['HF_ENDPOINT']='https://hf-mirror.com'
def launch(O,script,extra,name):
 receipt=O/name;assert not receipt.exists();cmd=[PY,'-B',str(G/'todo/runtime'/script),*extra]
 with (O/(name+'.log')).open('x') as f:p=subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 d={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':p.pid,'start_ticks':Path('/proc',str(p.pid),'stat').read_text().split()[21],'command':cmd,'script_sha256':hashlib.sha256(Path(cmd[2]).read_bytes()).hexdigest()};receipt.write_text(json.dumps(d,indent=2)+'\n');print(name,p.pid)
repo='WUrbane/rebindeval-h100x-results-20261128'
for root,out,script,receipt in [('a100-project','igsm300m_spectral_20261205','archive_h100x_checkpoints.py','ARCHIVER_LAUNCH.json'),('vt3h1p2b-h100x-20261205','vt3h1p2b_20261205','archive_vt3h_h100x_20261205.py','ARCHIVER_LAUNCH_20261205.json')]:
 O=B/'RebindEval-results'/out;R=B/'RebindEval-frozen'/root
 launch(O,script,['--root',str(R),'--work',str(O/'checkpoints'),'--repo',repo,'--visibility','public','--upload-workers','2','--watch'],receipt)
O=B/'RebindEval-results/vt3h1p2b_20261205';provenance={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'runtime':'Original 93-file VT3H bundle unchanged','orchestration':'Derived from verified coverage orchestration: original smoke then register both MAIN, original gates/drivers, require 48 S in addition to 480 evals, full ckpt archive/readback; no early optimizer-gap analysis.','files':[]}
for p in [G/'todo/runtime'/n for n in ['archive_vt3h_h100x_20261205.py','run_vt3h_h100x_20261205.py','run_vt3h_smoke_h100x_20261205.py']]:provenance['files'].append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
(O/'RUNTIME_PROVENANCE_20261205.json').write_text(json.dumps(provenance,indent=2)+'\n');launch(O,'run_vt3h_h100x_20261205.py',[],'SUPERVISOR_LAUNCH_20261205.json')
