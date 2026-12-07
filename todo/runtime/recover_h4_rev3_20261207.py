"""One bounded cache-only evaluation recovery; no repeated training or third attempt."""
import concurrent.futures,json,os,signal,time
from pathlib import Path
import queue_h4_h6_rev3_20261207 as q
B=q.B;O=q.O;S=q.S

def budget(b):
 C=q.R/f'scripts/h100x_{b}_rev3_20261207';root=S/b;rep=root/'smoke_h100x';cp=rep/'CAMPAIGN.json';c=json.loads(cp.read_text())
 while True:
  st=[json.loads((rep/'workers'/x['id']/'STATUS.json').read_text()) for x in c['cells'] if (rep/'workers'/x['id']/'STATUS.json').exists()]
  if len(st)==len(c['cells']) and all(x['status'] in ['failed','complete'] for x in st):break
  time.sleep(10)
 # The existing driver must finish before a replacement can read its claims.
 state=json.loads((rep/'RUN_STATE_h100x.json').read_text())
 while Path('/proc',str(state['pid'])).exists():time.sleep(5)
 failed=[s for s in st if s['status']=='failed']
 for s in failed:
  assert s['attempt']==1 and s['active_stage']=='evaluate'
  log=(rep/'workers'/s['cell']/'evaluate.attempt1.log').read_text()
  assert "Can't load tokenizer for 'gpt2'" in log,'unexpected failure; no retry'
  cell=next(x for x in c['cells'] if x['id']==s['cell'])
  assert json.loads((Path(cell['run_dir'])/'run_manifest.json').read_text())['status']=='pass'
 q.save(O/f'{b}_CACHE_RECOVERY.json',{'failed_cells':[s['cell'] for s in failed],'action':'one evaluator recovery via original worker; complete training reused','cache':'existing verified project GPT2 cache linked; no scientific code changed'})
 if failed:q.execute(C,root,rep,True)
 else:
  q.run([q.PY,C/'smoke_summary_e1.py','--campaign',cp],rep/'summary.log')
 assert json.loads((rep/'SMOKE_SUMMARY.json').read_text())['status']=='pass'
 q.save(O/f'{b}_STATUS.json',{'status':'SMOKE_PASS_WAIT_H3_DECISION'})
 while not q.ready():time.sleep(30)
 while not (O/'H6_STARTED.json').exists():
  if (O/'H6_FAILED.json').exists():raise RuntimeError('H6 failed')
  time.sleep(30)
 time.sleep(60)
 q.save(O/f'{b}_STATUS.json',{'status':'FORMAL_RUNNING'})
 q.execute(C,root,S/f'main_{b}',False)
 q.save(O/f'{b}_STATUS.json',{'status':'COMPLETE_PENDING_PACKAGING'})
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  jobs=[pool.submit(budget,b) for b in ['e1long','e1x4']]+[pool.submit(q.h6)]
  for f in jobs:
   try:f.result()
   except Exception as e:q.save(O/'RECOVERY_FAILURE.json',{'error':str(e),'no_further_retry':True});raise
