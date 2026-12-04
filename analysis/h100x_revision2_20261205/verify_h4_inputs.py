import json,hashlib,tarfile,shutil
from pathlib import Path
B=Path('/gemini/user/private');G=B/'RebindEval';D=G/'todo/e1x4_1p2b_inputs_20261205';R=B/'RebindEval-frozen/e1x4_1p2b_h100x_20261205';A=G/'analysis/h100x_revision2_20261205';m=json.loads((D/'INPUTS_MANIFEST.json').read_text());checks=[]
def verify(p,e):
 h=hashlib.sha256(p.read_bytes()).hexdigest();assert h==e['sha256'],str(p)
 if 'bytes' in e:assert p.stat().st_size==e['bytes']
 checks.append({'path':str(p),'sha256':h})
for e in m['files']:verify(D/e['file'],e)
t=m['data_tarball'];verify(D/t['file'],t)
assert not R.exists();R.mkdir()
with tarfile.open(D/t['file'],'r:gz') as tar:tar.extractall(R,filter='data')
for e in t['members']:verify(R/e['path'],e)
for e in m['not_shipped_already_on_h100x']:
 p=B/'RebindEval-frozen/a100-project'/e['registered_path'];verify(p,e);q=R/e['registered_path'];q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
shutil.copytree(D/'scripts',R/'scripts');shutil.copytree(D/'evidence/reports',R/'reports')
(A/'H4_INPUT_VERIFICATION.json').write_text(json.dumps({'status':'PASS','root':str(R),'checks':checks,'registration':'Not yet registered; A100 and OSU original evidence kept in separate roots; paths relocation and fresh per-budget smoke required.'},indent=2)+'\n');print('H4 verified',len(checks))
