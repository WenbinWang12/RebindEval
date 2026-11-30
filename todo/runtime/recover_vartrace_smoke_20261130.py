"""One second smoke attempt after canonical-path repair; resume only on verified PASS.
Original attempt logs and marker are preserved. Never retries a second failure.
"""
import datetime, hashlib, json, os, signal, subprocess, time
from pathlib import Path
B=Path('/gemini/user/private');G=B/'RebindEval';R=B/'RebindEval-frozen/vartrace1p2b-h100x-20261130'
O=B/'RebindEval-results/vartrace1p2b_20261130';E=R/'reports/RR_E4F_20261121'
S=E/'vartrace/1.2b/smoke_h100x';V=R/'scripts/rr_e4f_vartrace_h100x_20261127'
PY=B/'RebindEval-assets/envs/rebind-h100x/bin/python'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 assert read(O/'CONTROLLER_STATUS.json')['status']=='FAILED'
 assert read(B/'RebindEval-results/prelaunch_20261130/REMOTE_ARCHIVE_AUDIT.json')['status']=='PASS'
 cp=S/'CAMPAIGN.json';c=read(cp)
 for cell in c['cells']:
  s=read(S/'workers'/cell['id']/'STATUS.json')
  assert s['status']=='failed' and s['attempt']==1
  assert len(s['stages'])==1 and s['stages'][0]['stage']=='train'
  assert 'Training rows differ from the registration' in Path(s['stages'][0]['log']).read_text()
  assert not Path(cell['run_dir']).exists(), 'Never overwrite prior training outputs'
 subprocess.run([str(PY),str(V/'run_e1.py'),'--campaign',str(cp),'--campaign-sha256',sha(cp),'--host-class','h100x'],check=True)
 subprocess.run([str(PY),str(V/'smoke_summary_vt.py'),'--campaign',str(cp)],cwd=V,check=True)
 summary=S/'SMOKE_SUMMARY.json';s=read(summary)
 assert s['status']=='pass' and s['campaign_sha256']==sha(cp) and s['trainer_sha256']==sha(V/'train_surface.py')
 for cell in c['cells']:
  state=read(S/'workers'/cell['id']/'STATUS.json');assert state['status']=='complete' and state['attempt']==2
 # Only a fully passing smoke resolves the infrastructure failure. Preserve the
 # exact marker and controller evidence; scientific failure is never bypassed.
 history=O/'resolved_path_failure';history.mkdir()
 marker=E/'chain_h100x_vartrace_1p2b_20261130.FAILED';assert marker.exists()
 record={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'PASS','reason':'canonical path alias repaired; original frozen smoke passed attempt 2','summary':str(summary),'summary_sha256':sha(summary),'campaign_sha256':sha(cp),'original_marker_sha256':sha(marker)}
 (history/'RECOVERY.json').write_text(json.dumps(record,indent=2)+'\n')
 launch=read(O/'LAUNCH.json')
 for name in ('keep','work'):
  r=launch['processes'][name];p=Path('/proc')/str(r['pid'])
  assert p.exists() and p.joinpath('stat').read_text().split()[21]==r['start_ticks']
  assert [x.decode() for x in p.joinpath('cmdline').read_bytes().split(b'\0') if x]==r['command']
  os.kill(r['pid'],signal.SIGTERM)
 time.sleep(3)
 marker.rename(history/marker.name)
 for name in ('LAUNCH.json','CONTROLLER_STATUS.json','CONTROLLER_LAUNCH.json'):
  (O/name).rename(history/name)
 with (O/'controller.log').open('a') as log:
  proc=subprocess.Popen([str(PY),'-I','-B',str(G/'todo/runtime/run_vartrace1p2b_20261130.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 (O/'CONTROLLER_LAUNCH.json').write_text(json.dumps({'pid':proc.pid,'recovery':record},indent=2)+'\n')
 print('Smoke attempt 2 PASS; formal controller restarted',proc.pid,flush=True)
if __name__=='__main__':main()
