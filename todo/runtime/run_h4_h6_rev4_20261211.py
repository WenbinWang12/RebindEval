"""Validate both budget smokes, then run remaining H4/H6 across all eight GPUs."""
import concurrent.futures, datetime, fcntl, json, subprocess, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import queue_h4_h6_rev3_20261207 as q
B=q.B;G=q.G;R=q.R;O=B/'RebindEval-results/e1x4_rev4_20261211';S=R/'reports/RR_E1X4_H100X_REV4_20261211'
H6=R/'reports/RR_E1X4_H100X_REV3_20261207/main_e1x4_spectral_rev4_20261211'
def save(name,value):
 p=O/name;t=p.with_suffix('.tmp');t.write_text(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**value},indent=2)+'\n');t.replace(p)
def smoke(b):
 C=R/f'scripts/h100x_{b}_rev3_20261207';root=S/b
 q.execute(C,root,root/'smoke_h100x',True)
 summary=json.loads((root/'smoke_h100x/SMOKE_SUMMARY.json').read_text());assert summary['status']=='pass'
 save(b+'_SMOKE_PASS.json',summary)
def formal(name):
 if name=='H6':C=R/'scripts/h100x_e1x4_rev3_20261207';root=R/'reports/RR_E1X4_H100X_REV3_20261207/e1x4_spectral';rep=H6
 else:C=R/f'scripts/h100x_{name}_rev3_20261207';root=S/name;rep=S/f'main_{name}'
 save(name+'_STATUS.json',{'status':'RUNNING','campaign':str(rep/'CAMPAIGN.json')})
 q.execute(C,root,rep,False)
 save(name+'_STATUS.json',{'status':'COMPLETE_PENDING_PACKAGING','campaign':str(rep/'CAMPAIGN.json')})
def main():
 O.mkdir(exist_ok=True);lock=(O/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not (O/'STATUS.json').exists(),'no automatic restart'
 save('STATUS.json',{'status':'H4_SMOKES_RUNNING','gpus':list(range(8))})
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  futures=[pool.submit(smoke,b) for b in ['e1long','e1x4']]
  for f in concurrent.futures.as_completed(futures):f.result()
 save('STATUS.json',{'status':'H4_SMOKES_PASS_FORMAL_STARTING','formal_cells':21,'h6_reused_complete':3})
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  futures={'H6':pool.submit(formal,'H6')}
  # Give longest H6 a head start; no GPU is statically reserved after launch.
  time.sleep(80)
  assert not futures['H6'].done() or futures['H6'].exception() is None
  futures.update({b:pool.submit(formal,b) for b in ['e1long','e1x4']})
  save('STATUS.json',{'status':'H4_H6_FORMAL_RUNNING','gpus':list(range(8)),'formal_cells':21,'h6_reused_complete':3})
  for f in concurrent.futures.as_completed(futures.values()):f.result()
 save('STATUS.json',{'status':'ALL_FORMAL_COMPLETE_PENDING_PACKAGING','formal_cells':21,'h6_reused_complete':3})
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('FAILURE.json',{'error_type':type(e).__name__,'detail':str(e),'automatic_retry':False});raise
