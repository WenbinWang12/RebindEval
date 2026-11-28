"""Archive only this 144-cell registration with the existing verified per-cell archiver."""
import datetime,fcntl,json,os,time
from pathlib import Path
import archive_h100x_checkpoints as archive
from huggingface_hub import HfApi
B=Path('/gemini/user/private');R=B/'RebindEval-frozen/igsm130m-h100x-20261129'
O=B/'RebindEval-results/igsm130m_20261129';W=O/'checkpoints';REPO='WUrbane/rebindeval-h100x-results-20261128'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def main():
 W.mkdir(exist_ok=True);lock=(W/'archiver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 registered=archive.read(O/'REGISTRATION.json');expected={}
 for entry in registered['campaigns']:
  cp=Path(entry['campaign']);assert archive.sha(cp)==entry['sha256'];c=archive.read(cp)
  assert c['size']=='130m' and c['e4f']['stage']=='components'
  for cell in c['cells']:expected[cell['id']]=(cp,c,cell)
 assert len(expected)==144
 token=os.environ['HF_TOKEN'];archive.VISIBILITY='public';archive.configure_hf_transport();api=HfApi(token=token,endpoint=archive.ENDPOINT)
 while True:
  complete=[]
  for cp,c,cell in archive.completed_candidates(R):
   assert cell['id'] in expected and archive.sha(cp)==archive.sha(expected[cell['id']][0])
   def progress(value):archive.save(W/'STATUS.json',{'status':'UPLOADING','utc':now(),'completed_this_scan':len(complete),**value})
   receipt=archive.archive_cell(api,REPO,cp,c,cell,W,token,upload_workers=2,commit_batch=12,progress=progress)
   complete.append({'cell':cell['id'],'campaign_sha256':archive.sha(cp),'receipt':str(W/'cells'/archive.sha(cp)/cell['id']/'COMPLETE.json')})
   print(now(),'ARCHIVED',cell['id'],flush=True)
  archive.save(W/'COVERAGE.json',{'utc':now(),'expected':144,'verified_cells':len(complete),'status':'COMPLETE' if len(complete)==144 else 'PENDING','cells':complete})
  if len(complete)==144:return
  time.sleep(60)
if __name__=='__main__':
 try:main()
 except Exception as e:
  W.mkdir(exist_ok=True);archive.save(W/'FAILURE.json',{'utc':now(),'error_type':type(e).__name__,'http_status':getattr(getattr(e,'response',None),'status_code',None)})
  print('STOPPED',type(e).__name__,flush=True);raise SystemExit(1)
