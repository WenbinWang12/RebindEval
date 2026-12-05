"""H7: fresh smoke, blind pilot, conditional MAIN, preserved full archives."""
import datetime,fcntl,json,os,re,signal,socket,subprocess,time,zipfile
from pathlib import Path
import archive_vt3h32_h100x_20261206 as a
import h100x_pipeline as pipeline
B=Path('/gemini/user/private');G=B/'RebindEval';R=B/'RebindEval-frozen/vt3h1p2b-h100x-20261205';C=R/'scripts/rr_vartrace_v3_harder_20261203';S=R/'reports/RR_VT3H32_H100X_20261206';O=B/'RebindEval-results/vt3h32_1p2b_20261206';PY=B/'RebindEval-assets/envs/rebind-h100x/bin/python';DESIGN=G/'todo/vt3h/d1013_1p2b_20261206/DESIGN_VT3H_1P2B_D1013_20261206.json';REPO='WUrbane/rebindeval-h100x-results-20261128'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def status(s,**kw):a.save(O/'STATUS.json',{'utc':now(),'status':s,**kw})
def archiver_alive():
 d=a.read(O/'ARCHIVER_LAUNCH.json');p=Path('/proc')/str(d['pid']);assert p.exists() and (p/'stat').read_text().split()[21]==d['start_ticks'],'checkpoint archiver stopped'
 assert (p/'cmdline').read_bytes().decode().rstrip('\0').split('\0')==d['command'],'archiver identity changed'
def run(argv,log):
 with Path(log).open('a') as f:subprocess.run([str(x) for x in argv],stdout=f,stderr=subprocess.STDOUT,check=True)
def register(phase,source):
 name='smoke_h100x' if phase=='SMOKE' else f'{phase.lower()}_1p2b_{source}'
 cp=S/name/'CAMPAIGN.json';assert not cp.parent.exists(),'No automatic registration overwrite'
 argv=[PY,'-I',C/'prepare_vt3h32_campaign.py','--task','vt3','--size','1.2b','--phase',phase,'--design',DESIGN,'--root',R,'--code-dir',C,'--data',R/'data/rr_vartrace_v3_harder_d1013','--source-manifest',R/'reports/EXPECTED_SOURCES_1.2b_H100X.json','--report',cp.parent,'--run-root',B/'RebindEval-runs/vt3h32_1p2b_20261206'/name,'--host-class','h100x','--hostname',socket.gethostname(),'--gpus','0,1,2,3' if phase!='MAIN' else '0,1,2,3,4,5,6,7','--python',PY,'--microbatch','16','--sources',source]
 if phase=='SMOKE':argv+=['--smoke-tag','h7']
 (B/'RebindEval-runs/vt3h32_1p2b_20261206'/name).mkdir(parents=True,exist_ok=True)
 run(argv,O/'registration.log');c=a.read(cp);expected={'A':{'adamw':3e-5,'muon':3e-4},'M':{'adamw':3e-6,'muon':1e-4}}
 assert len(c['cells'])==(24 if phase=='MAIN' else 2)
 assert all(x['main_lr']==expected[x['source']][x['optimizer']] for x in c['cells'])
 run([PY,C/'gate_vt2.py','--campaign',cp,'--smoke-root',S],O/'gates.log')
 reg=O/'REGISTRATIONS.json';rows=a.read(reg) if reg.exists() else []
 rows.append({'phase':phase,'source':source,'path':str(cp),'sha256':a.sha(cp),'cells':len(c['cells'])});a.save(reg,rows);return cp
def drive(camps,label):
 procs=[]
 try:
  for cp in camps:
   with (cp.parent/'driver_h100x.log').open('a') as f:
    p=subprocess.Popen([str(PY),str(C/'run_vt2.py'),'--campaign',str(cp),'--campaign-sha256',a.sha(cp),'--host-class','h100x'],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);procs.append(p)
  a.save(O/(label+'_LAUNCH.json'),{'utc':now(),'pids':[p.pid for p in procs],'campaigns':[str(cp) for cp in camps]})
  while any(p.poll() is None for p in procs):
   archiver_alive();assert all(p.poll() in (None,0) for p in procs),'driver failure'
   sts=[a.read(f)['status'] for cp in camps for f in cp.parent.glob('workers/*/STATUS.json')]
   assert 'failed' not in sts,'worker failure'
   status(label,complete=sts.count('complete'),running=sts.count('running'));time.sleep(15)
  assert all(p.returncode==0 for p in procs)
 except Exception:
  for p in procs:
   if p.poll() is None:os.killpg(p.pid,signal.SIGSTOP)
  raise
 for cp in camps:
  assert all(a.read(cp.parent/'workers'/x['id']/'STATUS.json')['status']=='complete' for x in a.read(cp)['cells'])
def read_results(report_base,tag):
 # Invoked only AFTER the H7 blind pilot verdict has been persisted.
 for source in ['A','M']:
  out=O/'readings'/tag/source;out.mkdir(parents=True,exist_ok=True)
  run([PY,'-I',C/'vt3_analyze.py','--campaign',report_base/f'main_1p2b_{source}/CAMPAIGN.json','--rescore',G/'todo/vt3h/coverage_runtime_bundle/rescore/vt_rescore.py','--out',out],out/'analyzer.log')
def finalize(camps):
 files={};evals=0;cells=0
 for cp in camps:
  c=a.read(cp);files[str(cp.relative_to(R))]=cp
  for cell in c['cells']:
   cells+=1;p=cp.parent/'workers'/cell['id']/'STATUS.json';files[str(p.relative_to(R))]=p
   for step in cell['eval_steps']:
    p=Path(c['eval_root'])/cell['id']/f'step{step:04d}/COMPLETE.json';assert a.read(p)['status']=='pass';files[str(p.relative_to(R))]=p;evals+=1
   p=Path(cell['data_root'])/'DATA_AUDIT.json';files[str(p.relative_to(R))]=p
   p=cp.parent/'S'/cell['id']/'COMPLETE.json'
   if p.exists():files[str(p.relative_to(R))]=p
 assert cells==52 and evals==520
 while True:
  archiver_alive();n=0
  for cp in camps:
   c=a.read(cp)
   for cell in c['cells']:
    cd=O/'checkpoints/cells'/a.sha(cp)/cell['id']
    if (cd/'COMPLETE.json').exists():a.verify_cell_receipt(cp,c,cell,cd);n+=1
  if n==52:break
  status('RESULTS_COMPLETE_WAITING_ARCHIVE',verified=n);time.sleep(30)
 for name in ['RUNTIME_PROVENANCE.json','DATA_VERIFICATION.json','PILOT_GATE.txt','PILOT_VERDICT.json','REGISTRATIONS.json']:files[name]=O/name
 out=O/'package';out.mkdir(exist_ok=True);zp=out/'VT3H32_1P2B_H100X_20261206.zip'
 with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
  for name,p in files.items():z.write(p,name)
  z.writestr('MANIFEST.json',json.dumps({'cells':52,'evaluations':520,'files':[{'path':n,'sha256':a.sha(p),'bytes':p.stat().st_size} for n,p in files.items()]},indent=2))
 assert zp.stat().st_size<30_000_000
 with zipfile.ZipFile(zp) as z:assert z.testzip() is None
 receipt=pipeline.archive_package({'path':str(zp),'sha256':a.sha(zp),'bytes':zp.stat().st_size},REPO,out,visibility='public')
 a.save(out/'ACCEPTANCE.json',{'status':'PASS','cells':52,'evaluations':520,'checkpoints':52,'offhost':receipt});status('COMPLETE_ARCHIVED')
def main():
 O.mkdir(exist_ok=True);S.mkdir(exist_ok=True)
 lock=(O/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not (O/'STATUS.json').exists(),'No automatic rerun'
 assert a.read(O/'DATA_VERIFICATION.json')['status']=='PASS';archiver_alive()
 smoke=S/'smoke_h100x/CAMPAIGN.json'
 if (O/'RECOVERY_AUTHORIZATION.json').exists():
  recovery=a.read(O/'RECOVERY_AUTHORIZATION.json');assert a.sha(smoke)==recovery['campaign_sha256']
  assert not list(smoke.parent.glob('workers/*/STATUS.json')) and not list((smoke.parent/'claims').glob('*.json'))
  Path(a.read(smoke)['run_root']).mkdir(parents=True,exist_ok=True)
 else:smoke=register('SMOKE','A')
 drive([smoke],'SMOKE')
 run([PY,C/'smoke_summary_vt.py','--campaign',smoke],O/'smoke_summary.log');assert a.read(smoke.parent/'SMOKE_SUMMARY.json')['status']=='pass'
 pilots=[register('PILOT',source) for source in ['A','M']];drive(pilots,'PILOT')
 gate=subprocess.run([str(PY),'-I',str(G/'todo/vt3h/pilot_calibrate.py'),'--read','mean',*[str(cp.parent) for cp in pilots]],capture_output=True,text=True,check=True)
 (O/'PILOT_GATE.txt').write_text(gate.stdout);verdicts=re.findall(r'^GATE: (\S+)\s*$',gate.stdout,re.M);assert len(verdicts)==1
 verdict=verdicts[0];a.save(O/'PILOT_VERDICT.json',{'utc':now(),'read':'mean','verdict':verdict,'action':'MAIN_OFFSET32' if verdict in ['accept','too_easy'] else 'STOP_REQUIRES_FOLLOWUP'})
 if verdict not in ['accept','too_easy']:status('PILOT_GATE_STOPPED',verdict=verdict);return
 mains=[register('MAIN',source) for source in ['A','M']];drive(mains,'MAIN')
 finalize(pilots+mains)
 read_results(R/'reports/RR_VT3H_H100X_20261205','offset16');read_results(S,'offset32');status('COMPLETE_ARCHIVED_READINGS_READY')
if __name__=='__main__':
 try:main()
 except Exception as e:status('FAILED_STOPPED_FOR_INSPECTION',error_type=type(e).__name__,reason=str(e));raise
