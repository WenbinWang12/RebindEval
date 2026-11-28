"""One-shot smoke then authorized six-block chain; stop on retention or child failure."""
import datetime, fcntl, hashlib, json, os, signal, subprocess, time
from pathlib import Path
B=Path('/gemini/user/private'); G=B/'RebindEval'; R=B/'RebindEval-frozen/igsm130m-h100x-20261129'
O=B/'RebindEval-results/igsm130m_20261129'; E=R/'reports/RR_E4F_20261121'
PY=B/'RebindEval-assets/envs/rebind-h100x/bin/python'; V=R/'scripts/rr_e4f_igsm_h100x_20261127'
children={}
def save(name,value):
 p=O/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def launch(name,argv):
 with (O/(name+'.log')).open('a') as f:
  proc=subprocess.Popen([str(x) for x in argv],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 children[name]=proc
 receipt=json.loads((O/'LAUNCH.json').read_text()) if (O/'LAUNCH.json').exists() else {'utc':now(),'processes':{}}
 receipt['processes'][name]={'pid':proc.pid,'command':[str(x) for x in argv],'start_ticks':Path(f'/proc/{proc.pid}/stat').read_text().split()[21],'log':str(O/(name+'.log'))}
 save('LAUNCH.json',receipt);return proc
def healthy():
 return all(children[x].poll() is None for x in ('keep','work')) and not (E/'RETENTION_H100X.FAILED.json').exists()
def run(name,args):
 p=launch(name,args)
 while p.poll() is None:
  if not healthy():
   os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=30);raise RuntimeError('Retention unhealthy; stopped owned process group')
  time.sleep(5)
 if p.returncode:raise RuntimeError(f'{name} exit {p.returncode}; see {name}.log')
 print(now(),name,'PASS',flush=True)
def main():
 O.mkdir(exist_ok=True)
 (B/'RebindEval-runs/igsm130m_20261129/igsm/130m').mkdir(parents=True,exist_ok=True)
 lock=(O/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not (O/'LAUNCH.json').exists(),'Do not automatically rerun controller'
 assert json.loads((O/'GRAPH_PREFLIGHT.json').read_text())['status']=='PASS'
 assert not list(E.glob('*.FAILED'))
 for mode in ('keep','work'):launch(mode,[PY,'-I','-B',G/'todo/runtime/e4f_keep_spectra_h100x.py','--root',R,'--mode',mode,'--threads','8'])
 smoke=E/'igsm/130m/smoke_h100x/CAMPAIGN.json'
 run('smoke_driver',[PY,V/'run_e1.py','--campaign',smoke,'--campaign-sha256',hashlib.sha256(smoke.read_bytes()).hexdigest(),'--host-class','h100x'])
 run('smoke_summary',[PY,V/'smoke_summary_e1.py','--campaign',smoke])
 summary=json.loads((smoke.parent/'SMOKE_SUMMARY.json').read_text());assert summary['status']=='pass'
 save('CONTROLLER_STATUS.json',{'utc':now(),'status':'SMOKE_PASS_FORMAL_STARTING'})
 run('formal_chain',['bash',G/'todo/runtime/e4f_chain_h100x.sh',G/'todo/runtime/h100x_igsm_130m_20261129.env'])
 save('CONTROLLER_STATUS.json',{'utc':now(),'status':'FORMAL_CHAIN_DONE_PENDING_SPECTRA_ARCHIVE_AND_PACKAGING'})
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('CONTROLLER_STATUS.json',{'utc':now(),'status':'FAILED','error_type':type(e).__name__,'detail':str(e)})
  print(type(e).__name__,str(e),flush=True);raise SystemExit(1)
