import json,subprocess,sys,hashlib,datetime
from pathlib import Path
B=Path('/gemini/user/private');G=B/'RebindEval';R=B/'RebindEval-frozen/a100-project';O=B/'RebindEval-results/igsm300m_spectral_20261205';O.mkdir(exist_ok=True);PY=sys.executable
hist=B/'RebindEval-results/source_resolution_20261129/SPECTRAL_130M_KNOWN_ANSWER.json'
argv=[PY,'-B',str(G/'todo/runtime/igsm_spectral_h100x.py'),'--root',str(R),'--size','300m','--template',str(R/'reports/RR_SURFACE_V5_SCALE_20261024/300m/e1/CAMPAIGN.json'),'--code-dir',str(R/'scripts/rr_e4f_igsm_h100x_300m_20261128'),'--microbatch','16','--run-root',str(B/'RebindEval-runs/igsm300m_spectral_h100x_20261205'),'--registrar',str(R/'scripts/rr_e4f_stage_tools_20261121/prepare_e4f_campaign.py'),'--s-evaluator',str(R/'scripts/rr_surface_v5_scale_20261024/eval_s_panel_opfix.py'),'--s-evaluator-sha256','601d277adae4d63753976e16b8a6bd4654a4b927181138e961e0a1644f824ea0','--selector',str(G/'todo/runtime/e4f_select_spectral_lr.py'),'--historical-130m-check',str(hist),'--historical-130m-check-sha256',hashlib.sha256(hist.read_bytes()).hexdigest(),'--amendment',str(G/'todo/AMENDMENT_H100X_REVISION2_20261205.md'),'--python',PY]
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
receipt=launch(argv,'runner');(O/'RUNNER_LAUNCH.json').write_text(json.dumps(receipt,indent=2)+'\n');print('H1 runner pid',receipt['pid'])
