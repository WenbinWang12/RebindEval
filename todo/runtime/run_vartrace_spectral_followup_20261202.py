"""Launch allocated spectral continuation; monitor existing retention identities."""
import datetime, fcntl, json, os, signal, subprocess, time
from pathlib import Path
B=Path('/gemini/user/private');G=B/'RebindEval';R=B/'RebindEval-frozen/vartrace1p2b-h100x-20261130'
O=B/'RebindEval-results/vartrace1p2b_20261130';E=R/'reports/RR_E4F_20261121'
S=O/'spectral_followup_20261202';S.mkdir(exist_ok=True)
def save(name,obj):
 p=S/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def healthy():
 assert not (E/'RETENTION_H100X.FAILED.json').exists(),'retention fatal marker'
 receipt=json.loads((O/'LAUNCH.json').read_text())
 for key in ['keep','work']:
  d=receipt['processes'][key];pr=Path('/proc')/str(d['pid'])
  assert (pr/'stat').read_text().split()[21]==d['start_ticks'],key+' PID identity'
  assert (pr/'cmdline').read_bytes().decode().rstrip('\0').split('\0')==d['command'],key+' command identity'
def main():
 lock=(S/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not (S/'LAUNCH.json').exists(),'No automatic rerun'
 healthy();assert not list(E.glob('*.FAILED*'))
 argv=['bash',str(G/'todo/runtime/e4f_spectral_followup_h100x.sh'),str(G/'todo/runtime/h100x_vartrace_1p2b_spectral_select_20261202.env')]
 with (S/'chain.log').open('a') as log:
  p=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 save('LAUNCH.json',{'utc':now(),'pid':p.pid,'start_ticks':Path(f'/proc/{p.pid}/stat').read_text().split()[21],'command':argv})
 save('STATUS.json',{'utc':now(),'status':'RUNNING'})
 while p.poll() is None:
  try:healthy()
  except Exception:
   os.killpg(p.pid,signal.SIGSTOP)
   save('STATUS.json',{'utc':now(),'status':'SAFETY_STOP_RETENTION_FAILURE','pid':p.pid})
   raise
  time.sleep(10)
 assert p.returncode==0,'followup chain failed; inspect retained logs/markers'
 save('STATUS.json',{'utc':now(),'status':'SELECTION_AND_REST_COMPLETE_PENDING_PACKAGING'})
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('FAILURE.json',{'utc':now(),'error_type':type(e).__name__,'detail':str(e)})
  raise
