from pathlib import Path
import ast,json,hashlib
G=Path('/gemini/user/private/RebindEval/todo/runtime')
s=(G/'archive_coverage_h100x_20261205.py').read_text().replace('RR_VT3W_H100X_20261205','RR_VT3H_H100X_20261205').replace('RR-vartrace-v3-coverage','RR-vartrace-v3-harder-depth6_9').replace('coverage-h100x-checkpoint','vt3h-h100x-checkpoint')
a=G/'archive_vt3h_h100x_20261205.py';a.write_text(s)
s=(G/'run_coverage_h100x_20261205.py').read_text().replace('import datetime,fcntl,json,os,signal,subprocess,time,zipfile','import datetime,fcntl,json,os,signal,subprocess,time,zipfile,socket').replace('archive_coverage_h100x_20261205','archive_vt3h_h100x_20261205').replace('coverage130m-h100x-20261203','vt3h1p2b-h100x-20261205').replace('rr_vartrace_v3_coverage_20261026','rr_vartrace_v3_harder_20261203').replace('RR_VT3W_H100X_20261205','RR_VT3H_H100X_20261205').replace('coverage130m_20261203','vt3h1p2b_20261205').replace('main_130m_','main_1p2b_').replace('VT3W_130M_H100X','VT3H_1P2B_H100X').replace('Gate 48 assigned coverage cells','Gate 48 assigned VT3H cells').replace('Raw results verified; six-world analysis requires authoritative w0-2 results and deduplication of any other-host executions.','VT3H both sources complete; no optimizer-gap analysis performed before both finished.')
s=s.replace("   data=Path(cell['data_root']);", "   sp=cp.parent/'S'/cell['id']/'COMPLETE.json';assert archive.read(sp)['status']=='pass';entries[str(sp.relative_to(R))]=sp\n   data=Path(cell['data_root']);")
s=s.replace(" subprocess.run([str(PY),str(C/'smoke_summary_vt.py'),'--campaign',str(sm)],check=True)"," while not (sm.parent/'SMOKE_SUMMARY.json').exists():\n  smoke_state=archive.read(O/'SMOKE_CONTROLLER_STATUS.json');assert smoke_state['status']!='FAILED_STOPPED_FOR_INSPECTION',smoke_state\n  time.sleep(10)")
s=s.replace(" archive_alive();camps=[S/f'main_1p2b_{s}/CAMPAIGN.json' for s in ['A','M']]",''' archive_alive();camps=[]
 for source in ['A','M']:
  cp=S/f'main_1p2b_{source}/CAMPAIGN.json';assert not cp.exists(),'No automatic re-registration'
  argv=[str(PY),str(C/'prepare_vt3h_campaign.py'),'--task','vt3','--size','1.2b','--phase','MAIN','--design',str(R/'reports/DESIGN_VT3H_20261203.json'),'--root',str(R),'--code-dir',str(C),'--data',str(R/'data/rr_vartrace_v3_harder_d69'),'--source-manifest',str(R/'reports/EXPECTED_SOURCES_1.2b_H100X.json'),'--report',str(cp.parent),'--run-root',str(B/'RebindEval-runs/vt3h1p2b_h100x_20261205'),'--host-class','h100x','--hostname',socket.gethostname(),'--gpus','0,1,2,3,4,5,6,7','--python',str(PY),'--microbatch','16','--sources',source]
  subprocess.run(argv,check=True)
  campaign=archive.read(cp);expected={'A':{'adamw':3e-5,'muon':3e-4},'M':{'adamw':3e-6,'muon':1e-4}}[source]
  assert len(campaign['cells'])==24 and all(c['main_lr']==expected[c['optimizer']] for c in campaign['cells'])
  camps.append(cp)
 registrations={'utc':now(),'status':'REGISTERED_PENDING_FORMAL_GATE','campaigns':[{'path':str(cp),'sha256':archive.sha(cp),'cells':24} for cp in camps]}
 archive.save(O/'REGISTRATION_20261205.json',registrations)
 archive.save(G/'todo/H100X_VT3H_MAIN_REGISTRATION_20261205.json',registrations)''')
ast.parse(s);(G/'run_vt3h_h100x_20261205.py').write_text(s)
t=(G/'test_coverage_h100x_archiver.py').read_text().replace('archive_coverage_h100x_20261205','archive_vt3h_h100x_20261205').replace('RR_VT3W_H100X_20261205','RR_VT3H_H100X_20261205').replace('RR-vartrace-v3-coverage','RR-vartrace-v3-harder-depth6_9').replace('coverage-h100x-checkpoint','vt3h-h100x-checkpoint');(G/'test_vt3h_h100x_archiver.py').write_text(t)
