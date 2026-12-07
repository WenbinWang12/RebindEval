"""Fresh-host H4 smoke recovery and H6 continuation; no failed scientific retry."""
import concurrent.futures,datetime,fcntl,hashlib,json,subprocess,time
from pathlib import Path
B=Path('/gemini/user/private');G=B/'RebindEval';R=B/'RebindEval-frozen/e1x4_1p2b_h100x_20261205';O=B/'RebindEval-results/e1x4_rev3_20261207';S=R/'reports/RR_E1X4_H100X_REV3_20261207';H=B/'RebindEval-frozen/igsm1p2b-h100x-20261207/reports/RR_E4F_20261121/igsm/1.2b';PY=B/'RebindEval-assets/envs/rebind-h100x/bin/python'
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2)+'\n')
def run(cmd,log):
 with log.open('a') as f:subprocess.run([str(x) for x in cmd],stdout=f,stderr=subprocess.STDOUT,check=True)
def ready():
 if list(H.parent.parent.glob('*.FAILED')):raise RuntimeError('H3 failed; dependent queue stopped')
 return (H/'E4F_SPECTRAL_LR_DECISION.FINAL').exists()
def register(b,phase,spectral=False):
 C=R/f'scripts/h100x_{b}_rev3_20261207';tag=b+('_spectral' if spectral else '');root=S/tag;root.mkdir(parents=True,exist_ok=True)
 report=root/'smoke_h100x' if phase=='SMOKE' else S/f'main_{tag}'
 runs=B/f'RebindEval-runs/e1x4_rev3_20261207/{tag}/{phase.lower()}';runs.mkdir(parents=True,exist_ok=True)
 cmd=[PY,'-I',G/'todo/runtime/prepare_h6_rev3_20261207.py' if spectral else C/'prepare_e1x4_4scale.py','--phase',phase,'--size','1.2b','--data-root',R/('data/rr_surface_v4_E1long' if b=='e1long' else 'data/rr_surface_v4_E1x4'),'--source-manifest',R/'reports/RR_VARTRACE_V1_20261024/EXPECTED_SOURCES_1.2b.json','--panel',R/'data/rr_surface_v4_E1s_selection/probe_S.jsonl','--report',report,'--run-root',runs,'--host','h100x','--microbatch','4']
 if spectral:cmd+=['--stack',C,'--decision',H/'E4F_SPECTRAL_LR_DECISION.json']
 run(cmd,O/f'{tag}_registration.log');return C,root,report

def execute(C,root,report,smoke):
 cp=report/'CAMPAIGN.json';run([PY,C/'gate_e1x4_4scale.py','--campaign',cp,'--smoke-root',root],report/'gate.log')
 run([PY,C/'run_e1.py','--campaign',cp,'--campaign-sha256',hashlib.sha256(cp.read_bytes()).hexdigest(),'--host-class','h100x'],report/'driver.log')
 if smoke:
  summary_dir=report/'retention_summary';summary_dir.mkdir(exist_ok=True)
  original=(C/'smoke_summary_e1.py').read_text()
  derived=original.replace('"weights_deleted": complete.get("weights_deleted_after_scoring") is True\n                          and not (run / f"weights-{step:04d}.pt").exists(),', '"weights_retained_verified": (run / f"weights-{step:04d}.pt").is_file()\n                          and sha(run / f"weights-{step:04d}.pt") == complete["weights_sha256"]\n                          and complete["weights_sha256"] == next(w["sha256"] for w in manifest["weight_reports"] if w["step"] == step),').replace('s["weights_deleted"]','s["weights_retained_verified"]')
  assert derived != original and '"weights_deleted"' not in derived
  (summary_dir/'smoke_summary_e1.py').write_text(derived)
  (summary_dir/'train_surface.py').symlink_to(C/'train_surface.py')
  save(summary_dir/'PROVENANCE.json',{'source_sha256':hashlib.sha256(original.encode()).hexdigest(),'derived_sha256':hashlib.sha256(derived.encode()).hexdigest(),'reason':'preserved weight bytes verified against trainer/evaluator rather than deleted'})
  run([PY,summary_dir/'smoke_summary_e1.py','--campaign',cp],report/'summary.log');assert json.loads((report/'SMOKE_SUMMARY.json').read_text())['status']=='pass'
def budget(b):
 try:
  smoke=register(b,'SMOKE');formal=register(b,'E1')
  save(O/f'{b}_STATUS.json',{'status':'SMOKE_RUNNING_FORMAL_REGISTERED'})
  execute(*smoke,True);save(O/f'{b}_STATUS.json',{'status':'SMOKE_PASS_WAIT_H3_DECISION'})
  while not ready():time.sleep(30)
  # Longest H6 starts ahead of H4; require its passing smoke and formal launch marker.
  while not (O/'H6_STARTED.json').exists():
   if (O/'H6_FAILED.json').exists():raise RuntimeError('H6 failed')
   time.sleep(30)
  save(O/f'{b}_STATUS.json',{'status':'FORMAL_RUNNING'});execute(*formal,False)
  save(O/f'{b}_STATUS.json',{'status':'COMPLETE_PENDING_PACKAGING'})
 except Exception as e:save(O/f'{b}_FAILED.json',{'error':str(e)});raise

def h6():
 try:
  while not ready():time.sleep(30)
  d=json.loads((H/'E4F_SPECTRAL_LR_DECISION.json').read_text())
  D=G/'analysis/h100x_rev3_20261207';save(D/'IGSM_1P2B_FINAL_DECISION.json',d)
  save(D/'IGSM_1P2B_DECISION_RECEIPT.json',{'sha256':hashlib.sha256((H/'E4F_SPECTRAL_LR_DECISION.json').read_bytes()).hexdigest(),'published_local_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
  if not any(v['final'] for v in d['decision'].values()):save(O/'H6_STARTED.json',{'status':'NO_RESOLVED_ARMS'});return
  smoke=register('e1x4','SMOKE',True);execute(*smoke,True)
  formal=register('e1x4','E1',True)
  save(O/'H6_STARTED.json',{'status':'FORMAL_STARTING','campaign':str(formal[2]/'CAMPAIGN.json')})
  execute(*formal,False);save(O/'H6_COMPLETE.json',{'status':'COMPLETE_PENDING_PACKAGING'})
 except Exception as e:save(O/'H6_FAILED.json',{'error':str(e)});raise
if __name__=='__main__':
 lock=(O/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not S.exists(),'no automatic retry'
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  fs=[pool.submit(budget,b) for b in ['e1long','e1x4']]+[pool.submit(h6)]
  for f in fs:f.result()
