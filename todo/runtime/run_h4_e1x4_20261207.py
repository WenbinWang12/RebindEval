"""H4: budget-specific original smoke/gate, then sixteen formal cells."""
import concurrent.futures,datetime,fcntl,json,os,socket,subprocess,time
from pathlib import Path
B=Path('/gemini/user/private');G=B/'RebindEval';R=B/'RebindEval-frozen/e1x4_1p2b_h100x_20261205';O=B/'RebindEval-results/e1x4_1p2b_20261207';S=R/'reports/RR_E1X4_H100X_20261207';PY=B/'RebindEval-assets/envs/rebind-h100x/bin/python'
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def run(cmd,log):
 with log.open('a') as f:subprocess.run([str(x) for x in cmd],stdout=f,stderr=subprocess.STDOUT,check=True)
def budget(b):
 C=R/f'scripts/h100x_{b}_20261207';root=S/b;root.mkdir(parents=True,exist_ok=True);data='E1long' if b=='e1long' else 'E1x4'
 try:
  for phase in ['SMOKE','E1']:
   report=root/('smoke_h100x' if phase=='SMOKE' else 'main_h100x');runs=B/f'RebindEval-runs/e1x4_1p2b_20261207/{b}/{phase.lower()}';runs.mkdir(parents=True,exist_ok=True)
   # formal discovery expects main_* directly under the report base
   if phase=='E1':report=S/f'main_{b}'
   assert not report.exists()
   run([PY,'-I',C/'prepare_e1x4_4scale.py','--phase',phase,'--size','1.2b','--data-root',R/f'data/rr_surface_v4_{data}','--source-manifest',R/'reports/RR_VARTRACE_V1_20261024/EXPECTED_SOURCES_1.2b.json','--panel',R/'data/rr_surface_v4_E1s_selection/probe_S.jsonl','--report',report,'--run-root',runs,'--host','h100x','--microbatch','4'],O/f'{b}_registration.log')
   cp=report/'CAMPAIGN.json'
   run([PY,C/'gate_e1x4_4scale.py','--campaign',cp,'--smoke-root',root],O/f'{b}_gate.log')
   import hashlib
   digest=hashlib.sha256(cp.read_bytes()).hexdigest()
   save(O/f'{b}_STATUS.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':phase+'_RUNNING','campaign':str(cp),'sha256':digest})
   run([PY,C/'run_e1.py','--campaign',cp,'--campaign-sha256',digest,'--host-class','h100x'],report/'driver_h100x.log')
   if phase=='SMOKE':
    run([PY,C/'smoke_summary_e1.py','--campaign',cp],O/f'{b}_smoke_summary.log')
    assert json.loads((report/'SMOKE_SUMMARY.json').read_text())['status']=='pass'
  save(O/f'{b}_STATUS.json',{'status':'COMPLETE_PENDING_ACCEPTANCE'})
 except Exception as e:
  save(O/f'{b}_STATUS.json',{'status':'FAILED_STOPPED','type':type(e).__name__,'reason':str(e)});raise
if __name__=='__main__':
 lock=(O/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not list(O.glob('*_STATUS.json')),'no automatic rerun'
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  for f in [pool.submit(budget,b) for b in ['e1long','e1x4']]:f.result()
