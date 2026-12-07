"""Resume successful smoke after explicit retention-only summary correction."""
import argparse,json,hashlib,datetime
from pathlib import Path
import igsm_spectral_h3_20261207 as r
B=Path('/gemini/user/private');O=B/'RebindEval-results/igsm1p2b_spectral_20261207';G=B/'RebindEval';R=B/'RebindEval-frozen/igsm1p2b-h100x-20261207'
argv=json.loads((O/'RUNNER_LAUNCH.json').read_text())['command'][3:]
# Receipt command starts python,-B,runner.py.
d={argv[i][2:].replace('-','_'):argv[i+1] for i in range(0,argv.index('--execute'),2)}
tail=argv[argv.index('--execute')+1:];d.update({tail[i][2:].replace('-','_'):tail[i+1] for i in range(0,len(tail),2)})
for k in ['root','template','code_dir','run_root','registrar','s_evaluator','selector','amendment','task01_acceptance','task02_acceptance','launch_receipt','historical_130m_check']:d[k]=Path(d[k])
d['gpus']=[int(x) for x in d['gpus'].split(',')];d['microbatch']=int(d['microbatch']);a=argparse.Namespace(**d)
summary=R/'reports/RR_E4F_20261121/igsm/1.2b/smoke_h100x/SMOKE_SUMMARY.json';assert r.read(summary)['status']=='pass'
marker=R/'reports/RR_E4F_20261121/chain_h100x_igsm_1.2b_spectral.FAILED';assert 'Original smoke summary did not pass' in marker.read_text()
marker.rename(O/'retained_summary/RESOLVED_CONTROLLER_FAILURE.json')
pro=r.preflight(a);(O/'RESUME_PREFLIGHT.json').write_text(json.dumps(pro,indent=2)+'\n');runner=r.Runner(a,pro)
try:runner.safety();runner.run()
except Exception as e:r.save_new(marker,{'error':str(e),'no_automatic_retry':True});raise
