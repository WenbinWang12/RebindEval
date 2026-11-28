"""Wait for all registered 130M outputs; package/reproduce, archive, verify checkpoint coverage."""
import datetime,fcntl,json,os,subprocess,time,zipfile
from pathlib import Path
import archive_h100x_checkpoints as a
import h100x_pipeline as pipeline
B=Path('/gemini/user/private');G=B/'RebindEval';O=B/'RebindEval-results/igsm130m_20261129'
R=B/'RebindEval-frozen/igsm130m-h100x-20261129';E=R/'reports/RR_E4F_20261121';W=O/'checkpoints';OUT=O/'packages'
PY=B/'RebindEval-assets/envs/rebind-h100x/bin/python';REPO='WUrbane/rebindeval-h100x-results-20261128'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def inspect():
 registered=a.read(O/'REGISTRATION.json');counts={'registered':0,'workers_complete':0,'evaluations':0,'spectra':0,'checkpoints_archived':0};pending=[]
 for rec in registered['campaigns']:
  cp=Path(rec['campaign']);assert a.sha(cp)==rec['sha256'];c=a.read(cp)
  for cell in c['cells']:
   cid=cell['id'];counts['registered']+=1;sp=cp.parent/'workers'/cid/'STATUS.json'
   st=a.read(sp) if sp.exists() else {}
   if st.get('status')=='failed':raise ValueError('Formal worker failure: '+cid)
   if st.get('status')=='complete':counts['workers_complete']+=1
   else:pending.append(cid+':worker')
   for step in cell['eval_steps']:
    ep=cp.parent/'evaluations'/cid/f'step{step:04d}'/'COMPLETE.json'
    if ep.exists() and a.read(ep).get('status')=='pass':counts['evaluations']+=1
    else:pending.append(cid+':evaluation:'+str(step))
   dw=R/'reports/RR_E4F_20261121_DW_SPECTRA/igsm/130m/components'/c['e4f']['block']/cid
   if (dw/'DW_SPECTRA.json').exists() and (dw/'DW_SIGMA.npz').exists() and a.read(dw/'DW_SPECTRA.json').get('sigma_file_sha256')==a.sha(dw/'DW_SIGMA.npz'):counts['spectra']+=1
   else:pending.append(cid+':spectra')
   cell_dir=W/'cells'/a.sha(cp)/cid
   if (cell_dir/'COMPLETE.json').exists():a.verify_cell_receipt(cp,c,cell,cell_dir);counts['checkpoints_archived']+=1
 assert counts['registered']==144
 return counts,pending

def main():
 OUT.mkdir(exist_ok=True);lock=(O/'finalizer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  if list(E.glob('*.FAILED*')):raise ValueError('Experiment failure marker; stop finalization')
  if (O/'CONTROLLER_STATUS.json').exists() and a.read(O/'CONTROLLER_STATUS.json').get('status')=='FAILED':raise ValueError('Controller failed')
  counts,pending=inspect();a.save(O/'FINALIZATION_STATUS.json',{'utc':now(),'status':'WAITING_FOR_OUTPUTS','counts':counts,'pending_count':len(pending)})
  if not pending:break
  time.sleep(60)
 name='E4F_IGSM_130M_20261129';package=OUT/(name+'_h100x.zip')
 if not (OUT/'RESULTS_VERIFIED.json').exists():
  with (OUT/'packager.log').open('a') as log:
   subprocess.run([str(PY),'-I','-B',str(G/'todo/packaging/make_e4f_components_pkg_h100x_130m_20261129.py'),'--profile','h100x','--sizes','130m','--out',str(OUT),'--name',name],stdout=log,stderr=subprocess.STDOUT,check=True)
  chk=a.read(OUT/'part_h100x_check.json');assert chk['cells']==144 and chk['evaluation_steps']==1440 and chk['units_not_reproduced']==0 and chk['scoring_conflicts']==0
  with zipfile.ZipFile(package) as z:assert z.testzip() is None
  a.save(OUT/'RESULTS_VERIFIED.json',{'utc':now(),'checks':chk,'path':str(package),'bytes':package.stat().st_size,'sha256':a.sha(package)})
 spectra=OUT/(name+'_spectra_h100x.zip')
 if not spectra.exists():
  root=R/'reports/RR_E4F_20261121_DW_SPECTRA/igsm/130m/components';files=sorted(root.glob('*/*/DW_*'));assert len(files)==288
  with zipfile.ZipFile(spectra,'x',zipfile.ZIP_DEFLATED) as z:
   for p in files:z.write(p,str(p.relative_to(root)))
 with zipfile.ZipFile(spectra) as z:assert z.testzip() is None
 for path,receipt in [(package,'OFFHOST_RECEIPT.json'),(spectra,'SPECTRA_OFFHOST_RECEIPT.json')]:
  if not (OUT/receipt).exists():pipeline.archive_package({'path':str(path),'bytes':path.stat().st_size,'sha256':a.sha(path)},REPO,OUT,receipt,visibility='public')
 while True:
  counts,pending=inspect();assert not pending
  value={'utc':now(),'status':'PASS' if counts['checkpoints_archived']==144 else 'RESULTS_ARCHIVED_PENDING_CHECKPOINTS','acceptance_complete':counts['checkpoints_archived']==144,'counts':counts,'checks':a.read(OUT/'part_h100x_check.json'),'offhost':a.read(OUT/'OFFHOST_RECEIPT.json'),'spectra_offhost':a.read(OUT/'SPECTRA_OFFHOST_RECEIPT.json')}
  a.save(O/'ACCEPTANCE.json',value)
  if value['acceptance_complete']:return
  time.sleep(60)
if __name__=='__main__':
 try:main()
 except Exception as e:
  a.save(O/'FINALIZATION_FAILURE.json',{'utc':now(),'error_type':type(e).__name__});print('STOPPED',type(e).__name__,flush=True);raise SystemExit(1)
