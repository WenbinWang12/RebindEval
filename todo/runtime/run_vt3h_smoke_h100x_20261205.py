"""Run the frozen VT3H smoke using shared GPU locks, then the original summary."""
import datetime,fcntl,hashlib,json,subprocess,sys
from pathlib import Path
B=Path('/gemini/user/private');R=B/'RebindEval-frozen/vt3h1p2b-h100x-20261205';C=R/'scripts/rr_vartrace_v3_harder_20261203';O=B/'RebindEval-results/vt3h1p2b_20261205';CP=R/'reports/RR_VT3H_H100X_20261205/smoke_h100x/CAMPAIGN.json'
def save(status,**extra):
 p=O/'SMOKE_CONTROLLER_STATUS.json';t=p.with_suffix('.tmp');t.write_text(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':status,**extra},indent=2)+'\n');t.replace(p)
def main():
 with (O/'smoke_controller.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert not (O/'SMOKE_CONTROLLER_STATUS.json').exists(),'No automatic rerun'
  sha=hashlib.sha256(CP.read_bytes()).hexdigest();assert sha=='4c2ea63543a4ce251cffe81bc628720bfa65abb14dab4827cd071467f83bd346'
  save('DRIVER_STARTED_WAITING_OR_RUNNING',campaign_sha256=sha)
  subprocess.run([sys.executable,str(C/'run_vt2.py'),'--campaign',str(CP),'--campaign-sha256',sha,'--host-class','h100x'],check=True)
  subprocess.run([sys.executable,str(C/'smoke_summary_vt.py'),'--campaign',str(CP)],check=True)
  assert json.loads((CP.parent/'SMOKE_SUMMARY.json').read_text())['status']=='pass'
  save('SMOKE_PASSED_MAIN_NOT_REGISTERED',campaign_sha256=sha)
if __name__=='__main__':
 try:main()
 except Exception as exc:save('FAILED_STOPPED_FOR_INSPECTION',reason=str(exc));raise
