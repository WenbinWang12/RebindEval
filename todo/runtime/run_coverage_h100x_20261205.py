"""Gate 48 assigned coverage cells on original smoke; preserve and archive outputs."""
import datetime,fcntl,json,os,signal,subprocess,time,zipfile
from pathlib import Path
import archive_coverage_h100x_20261205 as archive
import h100x_pipeline as pipeline
B=Path('/gemini/user/private');G=B/'RebindEval';R=B/'RebindEval-frozen/coverage130m-h100x-20261203';C=R/'scripts/rr_vartrace_v3_coverage_20261026';S=R/'reports/RR_VT3W_H100X_20261205';O=B/'RebindEval-results/coverage130m_20261203';PY=B/'RebindEval-assets/envs/rebind-h100x/bin/python';REPO='WUrbane/rebindeval-h100x-results-20261128'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(status,**kw):archive.save(O/'CONTROLLER_STATUS_20261205.json',{'utc':now(),'status':status,**kw})
def statuses(cp):
 c=archive.read(cp);return [archive.read(cp.parent/'workers'/x['id']/'STATUS.json') if (cp.parent/'workers'/x['id']/'STATUS.json').exists() else {'status':'not_started'} for x in c['cells']]
def archive_alive():
 d=archive.read(O/'ARCHIVER_LAUNCH_20261205.json');p=Path('/proc')/str(d['pid'])
 assert p.exists() and (p/'stat').read_text().split()[21]==d['start_ticks'],'archive process exited'
 assert (p/'cmdline').read_bytes().decode().rstrip('\0').split('\0')==d['command'],'archive process identity changed'
def finalize(camps):
 entries={};cells=0;evals=0
 for cp in camps:
  c=archive.read(cp);assert all(x['status']=='complete' for x in statuses(cp))
  entries[str(cp.relative_to(R))]=cp;gate=cp.parent/'EXECUTION_GATE.json';entries[str(gate.relative_to(R))]=gate
  for cell in c['cells']:
   cells+=1;st=cp.parent/'workers'/cell['id']/'STATUS.json';entries[str(st.relative_to(R))]=st
   for step in cell['eval_steps']:
    ep=Path(c['eval_root'])/cell['id']/f'step{step:04d}'/'COMPLETE.json';assert archive.read(ep)['status']=='pass';entries[str(ep.relative_to(R))]=ep;evals+=1
   data=Path(cell['data_root']);audit=data/'DATA_AUDIT.json';entries[str(audit.relative_to(R))]=audit
   for n in ['recipe.json','run_manifest.json']:
    p=Path(cell['run_dir'])/n;entries[f'trainer/{cell["id"]}/{n}']=p
 assert cells==48 and evals==480
 while True:
  archive_alive();archived=0
  for cp in camps:
   c=archive.read(cp)
   for cell in c['cells']:
    cd=O/'checkpoints/cells'/archive.sha(cp)/cell['id']
    if (cd/'COMPLETE.json').exists():archive.verify_cell_receipt(cp,c,cell,cd);archived+=1
  if archived==48:break
  save('RESULTS_COMPLETE_PENDING_CHECKPOINT_ARCHIVE',complete=48,archived=archived);time.sleep(30)
 for n in ['REGISTRATION_20261205.json','RUNTIME_PROVENANCE_20261205.json']:
  entries[n]=O/n
 out=O/'packages_20261205';out.mkdir(exist_ok=True);zpath=out/'VT3W_130M_H100X_20261205.zip'
 with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
  manifest=[]
  for name,p in sorted(entries.items()):
   z.write(p,name);manifest.append({'path':name,'bytes':p.stat().st_size,'sha256':archive.sha(p)})
  z.writestr('PACKAGE_MANIFEST.json',json.dumps({'cells':cells,'evaluations':evals,'files':manifest},indent=2))
 with zipfile.ZipFile(zpath) as z:assert z.testzip() is None
 assert zpath.stat().st_size<30_000_000,'Result ZIP exceeds runbook limit'
 receipt=pipeline.archive_package({'path':str(zpath),'bytes':zpath.stat().st_size,'sha256':archive.sha(zpath)},REPO,out,visibility='public')
 archive.save(out/'ACCEPTANCE.json',{'utc':now(),'status':'PASS','cells':48,'evaluations':480,'checkpoints_verified':48,'offhost':receipt,'analysis':'Raw results verified; six-world analysis requires authoritative w0-2 results and deduplication of any other-host executions.'})
 save('COMPLETE_ARCHIVED',cells=48,evaluations=480,checkpoints=48,package=str(zpath))
def main():
 lock=(O/'controller_20261205.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not (O/'CONTROLLER_STATUS_20261205.json').exists(),'No automatic rerun'
 sm=S/'smoke_h100x/CAMPAIGN.json';save('WAITING_FOR_SMOKE')
 while True:
  st=statuses(sm);assert not any(x['status']=='failed' for x in st),'smoke failed'
  if all(x['status']=='complete' for x in st):break
  time.sleep(10)
 subprocess.run([str(PY),str(C/'smoke_summary_vt.py'),'--campaign',str(sm)],check=True)
 assert archive.read(sm.parent/'SMOKE_SUMMARY.json')['status']=='pass'
 archive_alive();camps=[S/f'main_130m_{s}/CAMPAIGN.json' for s in ['A','M']]
 for cp in camps:subprocess.run([str(PY),str(C/'gate_vt2.py'),'--campaign',str(cp),'--smoke-root',str(S)],check=True)
 children=[]
 try:
  for cp in camps:
   with (cp.parent/'driver_h100x.log').open('a') as log:
    argv=[str(PY),str(C/'run_vt2.py'),'--campaign',str(cp),'--campaign-sha256',archive.sha(cp),'--host-class','h100x']
    p=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);children.append(p)
  archive.save(O/'DRIVERS_LAUNCH_20261205.json',{'utc':now(),'pids':[p.pid for p in children],'campaigns':[str(cp) for cp in camps]})
  while any(p.poll() is None for p in children):
   archive_alive();assert all(p.poll() in (None,0) for p in children),'formal driver failed'
   states=[x for cp in camps for x in statuses(cp)];assert not any(x['status']=='failed' for x in states),'formal worker failed'
   save('RUNNING',complete=sum(x['status']=='complete' for x in states),running=sum(x['status']=='running' for x in states),registered=48)
   time.sleep(15)
  assert all(p.returncode==0 for p in children)
 except Exception:
  for p in children:
   if p.poll() is None:os.killpg(p.pid,signal.SIGSTOP)
  raise
 finalize(camps)
if __name__=='__main__':
 try:main()
 except Exception as e:save('FAILED_STOPPED_FOR_INSPECTION',error_type=type(e).__name__,reason=str(e));raise
