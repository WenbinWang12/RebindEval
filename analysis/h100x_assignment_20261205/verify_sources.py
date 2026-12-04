import sys,json,hashlib
from pathlib import Path
B=Path('/gemini/user/private');R=B/'RebindEval-frozen/vt3h1p2b-h100x-20261205';C=R/'scripts/rr_vartrace_v3_harder_20261203';O=B/'RebindEval-results/vt3h1p2b_20261205';sys.path.insert(0,str(C))
from reuse.fantastic_loader import snapshot_file_manifest
src=B/'RebindEval/todo/vt3h/harder_runtime_bundle/manifests/EXPECTED_SOURCES_1.2b.json';d=json.loads(src.read_text());checks=[]
for s,e in d['sources'].items():
 p=B/'RebindEval-frozen/project/models'/Path(e['path']).name
 actual=snapshot_file_manifest(p);assert actual==e['file_manifest'],s
 h=hashlib.sha256()
 with (p/'model.safetensors').open('rb') as f:
  for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
 assert h.hexdigest()==e['weight_file_sha256'];e['path']=str(p);checks.append({'source':s,'path':str(p),'file_manifest':actual,'raw_weight_sha256':h.hexdigest()})
(R/'reports/EXPECTED_SOURCES_1.2b_H100X.json').write_text(json.dumps(d,indent=2)+'\n');(O/'SOURCE_VERIFICATION.json').write_text(json.dumps({'status':'PASS','relocation':'paths only','sources':checks},indent=2)+'\n');print('sources PASS')
