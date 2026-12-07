"""Publish H3's final decision in an isolated worktree as soon as it exists."""
from pathlib import Path
import datetime,hashlib,json,shutil,subprocess,time
B=Path('/gemini/user/private');G=B/'RebindEval';O=B/'RebindEval-results/igsm1p2b_spectral_20261207';R=B/'RebindEval-frozen/igsm1p2b-h100x-20261207/reports/RR_E4F_20261121';H=R/'igsm/1.2b';W=O/'decision-publisher'
def git(*args):return subprocess.run(['git',*map(str,args)],check=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
try:
 while not (H/'E4F_SPECTRAL_LR_DECISION.FINAL').exists():
  if list(R.glob('*.FAILED')):raise RuntimeError('H3 failure; no decision publication')
  time.sleep(30)
 p=H/'E4F_SPECTRAL_LR_DECISION.json';d=json.loads(p.read_text());assert d['complete'] and not d['extend']
 git('-C',G,'fetch','origin');git('-C',G,'worktree','add','--detach',W,'origin/main')
 D=W/'analysis/h100x_rev3_20261207';D.mkdir(exist_ok=True,parents=True)
 shutil.copy2(p,D/'IGSM_1P2B_FINAL_DECISION.json');shutil.copy2(H/'H100X_SPECTRAL_GRID_REPORT.json',D/'IGSM_1P2B_GRID_REPORT.json')
 (D/'IGSM_1P2B_DECISION_RECEIPT.json').write_text(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'unresolved':d['unresolved']},indent=2)+'\n')
 git('-C',W,'add','analysis/h100x_rev3_20261207');git('-C',W,'commit','-m','Publish final H100X iGSM 1.2B spectral learning-rate decision')
 for attempt in range(3):
  push=subprocess.run(['git','-C',str(W),'push','origin','HEAD:main'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  if push.returncode==0:break
  git('-C',W,'fetch','origin');git('-C',W,'rebase','origin/main')
 else:raise RuntimeError('Decision push failed after concurrent update retries')
 (O/'DECISION_PUBLISHED.json').write_text(json.dumps({'status':'PASS','commit':git('-C',W,'rev-parse','HEAD').stdout.strip()})+'\n')
except Exception as e:
 (O/'DECISION_PUBLICATION_FAILED.json').write_text(json.dumps({'error':str(e)})+'\n');raise
