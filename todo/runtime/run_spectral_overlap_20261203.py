"""Fill idle H100X GPUs using independent frozen spectral blocks."""
import datetime,fcntl,json,os,signal,subprocess,time
from pathlib import Path
B=Path('/gemini/user/private');G=B/'RebindEval';O=B/'RebindEval-results/vartrace1p2b_20261130';S=O/'overlap_20261203';S.mkdir(exist_ok=True)
E=B/'RebindEval-frozen/vartrace1p2b-h100x-20261130/reports/RR_E4F_20261121'
def save(v):
 p=S/'STATUS.json';t=p.with_suffix('.tmp');t.write_text(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**v},indent=2)+'\n');t.replace(p)
def identity(d):
 p=Path('/proc')/str(d['pid']);assert p.exists()
 if 'start_ticks' in d:assert (p/'stat').read_text().split()[21]==d['start_ticks']
def healthy():
 assert not list(E.glob('*.FAILED*')),'failure marker'
 rec=json.loads((O/'LAUNCH.json').read_text())['processes']
 for k in ['keep','work']:
  d=rec[k];identity(d);assert (Path('/proc')/str(d['pid'])/'cmdline').read_bytes().decode().rstrip('\0').split('\0')==d['command']
def main():
 lock=(S/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not (S/'STATUS.json').exists(),'no automatic rerun'
 healthy();old=json.loads((O/'spectral_followup_20261202/LAUNCH.json').read_text());identity(old)
 cmd=(Path('/proc')/str(old['pid'])/'cmdline').read_bytes().decode();assert 'h100x_vartrace_1p2b_spectral_rest_20261202.env' in cmd,cmd
 for block in ['k0-o21','k2-o21']:assert not (E/'vartrace/1.2b/spectral'/block).exists()
 os.kill(old['pid'],signal.SIGSTOP)
 children=[]
 try:
  for name in ['k0o21','k2o21']:
   healthy()
   argv=['bash',str(G/'todo/runtime/e4f_chain_h100x.sh'),str(G/f'todo/runtime/h100x_spectral_overlap_{name}_20261203.env')]
   with (S/(name+'.log')).open('a') as f:p=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   children.append(p)
  save({'status':'RUNNING','suspended_outer_shell':old,'chains':[p.pid for p in children]})
  while any(p.poll() is None for p in children):
   healthy();assert all(p.poll() in [None,0] for p in children),'overlap chain failed'
   time.sleep(10)
  assert all(p.returncode==0 for p in children)
  healthy();identity(old);os.kill(old['pid'],signal.SIGCONT)
  save({'status':'COMPLETE_OUTER_CHAIN_RESUMED','old_shell_pid':old['pid']})
 except Exception as e:
  for p in children:
   if p.poll() is None:os.killpg(p.pid,signal.SIGSTOP)
  save({'status':'FAILED_STOPPED_FOR_INSPECTION','error':str(e),'old_shell_pid':old['pid']});raise
if __name__=='__main__':main()
