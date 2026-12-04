from pathlib import Path
import json,hashlib,itertools
O=Path('/gemini/user/private/RebindEval-results/vt3h1p2b_20261205');R=Path('/gemini/user/private/RebindEval-frozen/vt3h1p2b-h100x-20261205');D=R/'data/rr_vartrace_v3_harder_d69'
v=json.loads((O/'DATA_VERIFICATION.json').read_text());out=[]
for x in v['files']:
 if x['pass']:continue
 p=D/x['file'];a=json.loads(p.read_text());m=p.parent/'manifest.json';a['manifest_sha256']=hashlib.sha256(m.read_bytes().replace(str(R).encode(),b'/home/wenbin/Muon_reasoning')).hexdigest();siblings=a['checks']['shared_probe_files_identical_to_siblings'];match=[]
 for keys in itertools.permutations(siblings):
  a['checks']['shared_probe_files_identical_to_siblings']={k:siblings[k] for k in keys}
  if hashlib.sha256((json.dumps(a,indent=2)+'\n').encode()).hexdigest()==x['expected_sha256']:match.append(keys)
 out.append({'file':x['file'],'matching_sibling_key_orders':match})
(O/'AUDIT_ORDER_DIAGNOSTIC.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
