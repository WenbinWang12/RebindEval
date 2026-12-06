import datetime,fcntl,json,os,signal,subprocess,time
from pathlib import Path
B=Path('/gemini/user/private');G=B/'RebindEval';R=B/'RebindEval-frozen/a100-project';O=B/'RebindEval-results/igsm300m_rest_20261207';O.mkdir(exist_ok=True);PY=B/'RebindEval-assets/envs/rebind-h100x/bin/python'
def main():
 lock=(O/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not (O/'LAUNCH.json').exists()
 children={};rec={}
 def launch(name,cmd):
  with (O/(name+'.log')).open('a') as f:p=subprocess.Popen([str(x) for x in cmd],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  children[name]=p;rec[name]={'pid':p.pid,'command':[str(x) for x in cmd]};(O/'LAUNCH.json').write_text(json.dumps(rec,indent=2)+'\n');return p
 for mode in ['keep','work']:launch(mode,[PY,'-B',G/'todo/runtime/e4f_keep_spectra_h100x.py','--root',R,'--mode',mode,'--threads','4'])
 time.sleep(5)
 assert all(p.poll() is None for p in children.values())
 chain=launch('chain',['bash',G/'todo/runtime/e4f_chain_igsm300m_rest_20261207.sh',G/'todo/runtime/h1_rest_20261207.env'])
 while chain.poll() is None:
  if any(children[k].poll() is not None for k in ['keep','work']) or (R/'reports/RR_E4F_20261121/RETENTION_H100X.FAILED.json').exists():
   os.killpg(chain.pid,signal.SIGSTOP);raise RuntimeError('retention failure; chain stopped')
  time.sleep(10)
 assert chain.returncode==0
 (O/'STATUS.json').write_text(json.dumps({'status':'COMPLETE_PENDING_PACKAGING','utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}))
if __name__=='__main__':
 try:main()
 except Exception as e:
  (O/'FAILURE.json').write_text(json.dumps({'type':type(e).__name__,'reason':str(e)}));raise
