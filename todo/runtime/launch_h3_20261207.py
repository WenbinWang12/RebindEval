import json,subprocess,sys,hashlib,datetime
from pathlib import Path
B=Path('/gemini/user/private');G=B/'RebindEval';R=B/'RebindEval-frozen/igsm1p2b-h100x-20261207';O=B/'RebindEval-results/igsm1p2b_spectral_20261207';O.mkdir(exist_ok=True);PY=sys.executable
hist=B/'RebindEval-results/source_resolution_20261129/SPECTRAL_130M_KNOWN_ANSWER.json'
argv=[PY,'-B',str(G/'todo/runtime/igsm_spectral_h3_20261207.py'),'--root',str(R),'--size','1.2b','--template',str(B/'RebindEval-frozen/project/reports/RR_SURFACE_V5_SCALE_20261024/1.2b/e1/CAMPAIGN.json'),'--code-dir',str(R/'scripts/igsm_h3_20261207'),'--microbatch','16','--gpus','0,1,2,3','--run-root',str(B/'RebindEval-runs/igsm1p2b_spectral_h100x_20261207'),'--registrar',str(R/'scripts/rr_e4f_stage_tools_20261121/prepare_e4f_campaign.py'),'--s-evaluator',str(R/'scripts/s_panel_20261207/eval_s_panel_opfix.py'),'--s-evaluator-sha256',hashlib.sha256((R/'scripts/s_panel_20261207/eval_s_panel_opfix.py').read_bytes()).hexdigest(),'--selector',str(G/'todo/runtime/e4f_select_spectral_lr.py'),'--historical-130m-check',str(hist),'--historical-130m-check-sha256',hashlib.sha256(hist.read_bytes()).hexdigest(),'--amendment',str(G/'todo/AMENDMENT_H100X_REV3_ACTIVATION_20261207.md'),'--python',PY]
p=subprocess.run(argv,check=True,capture_output=True,text=True);(O/'PREFLIGHT.json').write_text(p.stdout)
sys.path.insert(0,str(G/'todo/runtime'));import igsm_spectral_h100x as runner
accept=[B/'RebindEval-results/igsm_20261128/ACCEPTANCE.json',B/'RebindEval-results/vartrace1p2b_20261130/components_acceptance/ACCEPTANCE.json'];runner.task_priority(accept)
assert not (O/'RETENTION_LAUNCH.json').exists()
def launch(cmd,name):
 log=O/(name+'.log')
 with log.open('x') as f:p=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 return {'pid':p.pid,'start_ticks':Path('/proc',str(p.pid),'stat').read_text().split()[21],'command':cmd,'log':str(log)}
r={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'processes':{}}
for mode in ['keep','work']:r['processes'][mode]=launch([PY,'-B',str(G/'todo/runtime/e4f_keep_spectra_h100x.py'),'--root',str(R),'--mode',mode,'--threads','4'],mode)
(O/'RETENTION_LAUNCH.json').write_text(json.dumps(r,indent=2)+'\n')
argv+=['--execute','--task01-acceptance',str(accept[0]),'--task02-acceptance',str(accept[1]),'--launch-receipt',str(O/'RETENTION_LAUNCH.json')]
receipt=launch(argv,'runner');(O/'RUNNER_LAUNCH.json').write_text(json.dumps(receipt,indent=2)+'\n');print('H3 runner pid',receipt['pid'])
