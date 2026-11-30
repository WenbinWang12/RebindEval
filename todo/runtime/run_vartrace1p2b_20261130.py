"""VarTrace 1.2B on h100x: retention daemons on this root, then the frozen E4F chain
(registration, original smoke, execution gate, driver) for every item of the env file.
Stops the chain's process group if retention dies; never retries a cell or clears a marker."""
import datetime, fcntl, json, os, signal, subprocess, time
from pathlib import Path
B=Path('/gemini/user/private'); G=B/'RebindEval'; R=B/'RebindEval-frozen/vartrace1p2b-h100x-20261130'
O=B/'RebindEval-results/vartrace1p2b_20261130'; E=R/'reports/RR_E4F_20261121'
PY=B/'RebindEval-assets/envs/rebind-h100x/bin/python'; ENV=G/'todo/runtime/h100x_vartrace_1p2b_20261130.env'
children={}
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(name,value):
 p=O/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)
def launch(name,argv):
 with (O/(name+'.log')).open('a') as f:
  proc=subprocess.Popen([str(x) for x in argv],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 children[name]=proc
 receipt=json.loads((O/'LAUNCH.json').read_text()) if (O/'LAUNCH.json').exists() else {'utc':now(),'processes':{}}
 receipt['processes'][name]={'pid':proc.pid,'command':[str(x) for x in argv],'start_ticks':Path(f'/proc/{proc.pid}/stat').read_text().split()[21],'log':str(O/(name+'.log'))}
 save('LAUNCH.json',receipt);return proc
def healthy():
 return all(children[x].poll() is None for x in ('keep','work')) and not (E/'RETENTION_H100X.FAILED.json').exists()
def main():
 lock=(O/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not (O/'LAUNCH.json').exists(),'Do not automatically rerun controller'
 assert not list(E.glob('*.FAILED*'))
 for mode in ('keep','work'):launch(mode,[PY,'-I','-B',G/'todo/runtime/e4f_keep_spectra_h100x.py','--root',R,'--mode',mode,'--threads','8'])
 time.sleep(15);assert healthy(),'retention daemons did not start'
 save('CONTROLLER_STATUS.json',{'utc':now(),'status':'CHAIN_RUNNING'})
 p=launch('chain',['bash',G/'todo/runtime/e4f_chain_h100x.sh',ENV])
 while p.poll() is None:
  if not healthy():
   os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=60);raise RuntimeError('Retention unhealthy; stopped chain process group')
  time.sleep(10)
 if p.returncode:raise RuntimeError(f'chain exit {p.returncode}; see {E}/chain_h100x_vartrace_1p2b_20261130.log')
 save('CONTROLLER_STATUS.json',{'utc':now(),'status':'CHAIN_DONE_SPECTRAL_SELECTION_PENDING'})
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('CONTROLLER_STATUS.json',{'utc':now(),'status':'FAILED','error_type':type(e).__name__,'detail':str(e)})
  print(type(e).__name__,str(e),flush=True);raise SystemExit(1)
