"""Read-only experiment observer; writes local status only, never fetches GitHub."""
import datetime,fcntl,json,time
from pathlib import Path
B=Path('/gemini/user/private');E=B/'RebindEval-frozen/igsm130m-h100x-20261129/reports/RR_E4F_20261121';O=B/'RebindEval-results/igsm130m_20261129'
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
def main():
 lock=(O/'observer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  blocks={};failures=[];counts={k:0 for k in ['registered','complete','running','failed','evaluations','spectra']}
  for cp in sorted((E/'igsm/130m/components').glob('*/CAMPAIGN.json')):
   c=read(cp);bc={'registered':len(c.get('cells',[])),'complete':0,'running':0,'failed':0,'evaluations':0,'spectra':0}
   for cell in c.get('cells',[]):
    st=read(cp.parent/'workers'/cell['id']/'STATUS.json');status=st.get('status')
    if status in ('complete','running','failed'):bc[status]+=1
    if status=='failed':failures.append({'cell':cell['id'],'status_file':str(cp.parent/'workers'/cell['id']/'STATUS.json')})
   bc['evaluations']=len(list((cp.parent/'evaluations').glob('**/COMPLETE.json')))
   dw=E.parent/'RR_E4F_20261121_DW_SPECTRA/igsm/130m/components'/cp.parent.name
   bc['spectra']=len(list(dw.glob('*/DW_SPECTRA.json')))
   blocks[cp.parent.name]=bc
   for k in counts:counts[k]+=bc[k]
  value={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'igsm130m_144_new_components','counts':counts,'blocks':blocks,'failures':failures,'controller':read(O/'CONTROLLER_STATUS.json'),'checkpoint_archive':read(O/'checkpoints/COVERAGE.json'),'failed_markers':[str(x) for x in E.glob('*.FAILED*')],'smoke':read(E/'igsm/130m/smoke_h100x/SMOKE_SUMMARY.json')}
  temp=O/'LIVE_STATUS.json.tmp';temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(O/'LIVE_STATUS.json')
  time.sleep(30)
if __name__=='__main__':main()
