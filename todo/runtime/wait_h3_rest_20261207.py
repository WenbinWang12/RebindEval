import json,subprocess,time
from pathlib import Path
B=Path('/gemini/user/private');G=B/'RebindEval';O=B/'RebindEval-results/igsm1p2b_spectral_20261207';H=B/'RebindEval-results/e1x4_rev3_20261207'
while not (H/'H6_STARTED.json').exists():
 if (H/'H6_FAILED.json').exists():raise RuntimeError('H6 failed; stop queue')
 time.sleep(30)
time.sleep(60)
with (O/'rest.log').open('a') as f:r=subprocess.run(['bash',str(G/'todo/runtime/e4f_chain_h3_rest_20261207.sh'),str(G/'todo/runtime/h3_rest_20261207.env')],stdout=f,stderr=subprocess.STDOUT)
(O/'REST_STATUS.json').write_text(json.dumps({'status':'COMPLETE_PENDING_PACKAGING' if r.returncode==0 else 'FAILED','returncode':r.returncode})+'\n')
