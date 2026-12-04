import json,hashlib,subprocess,sys,concurrent.futures
from pathlib import Path
B=Path('/gemini/user/private'); G=B/'RebindEval'; R=B/'RebindEval-frozen/vt3h1p2b-h100x-20261205'; C=R/'scripts/rr_vartrace_v3_harder_20261203'; D=R/'data/rr_vartrace_v3_harder_d69'; O=B/'RebindEval-results/vt3h1p2b_20261205'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit(p):
 with (O/('audit_'+p.parent.name+'_'+p.name+'.log')).open('w') as log: subprocess.run([sys.executable,str(C/'vt3_audit.py'),'--data',str(p)],stdout=log,stderr=subprocess.STDOUT,check=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(audit,sorted(D.glob('w*/*'))))
expected={n:h for h,n in (line.split() for line in (G/'todo/vt3h/harder_runtime_bundle/data_sha256/rr_vartrace_v3_harder_d69.sha256').read_text().splitlines())}
checks=[]
for n,h in expected.items():
 p=D/n; raw=p.read_bytes(); normalized=raw.replace(str(R).encode(),b'/home/wenbin/Muon_reasoning')
 if p.name=='DATA_AUDIT.json':
  mp=p.parent/'manifest.json'; normalized=normalized.replace(sha(mp).encode(),hashlib.sha256(mp.read_bytes().replace(str(R).encode(),b'/home/wenbin/Muon_reasoning')).hexdigest().encode())
 checks.append({'file':n,'expected_sha256':h,'actual_sha256':sha(p),'normalized_sha256':hashlib.sha256(normalized).hexdigest(),'pass':hashlib.sha256(normalized).hexdigest()==h})
result={'status':'PASS' if all(x['pass'] for x in checks) else 'FAIL','files':checks,'jsonl_byte_matches':sum(x['file'].endswith('.jsonl') and x['actual_sha256']==x['expected_sha256'] for x in checks),'audits_pass':sum(json.loads(p.read_text())['status']=='pass' for p in D.glob('w*/*/DATA_AUDIT.json'))}
(O/'DATA_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k!='files'});print('mismatches',[x['file'] for x in checks if not x['pass']])
