"""Retain the verified archive implementation; extend discovery to Rev4 H4/H6."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import archive_e1x4_rev3_20261207 as a
def candidates(root):
 report=Path(root)/'reports'
 for directory in ['RR_E1X4_H100X_REV3_20261207','RR_E1X4_H100X_REV4_20261211']:
  for cp in sorted((report/directory).glob('main_*/CAMPAIGN.json')):
   c=a.read(cp)
   if set(c.get('hosts',{}))!={'h100x'} or c.get('phase')!='E1' or c.get('extension')!='E1X4_4SCALE':continue
   for cell in c['cells']:
    if directory.endswith('REV3_20261207') and cp.parent.name=='main_e1x4_spectral':
     st=cp.parent/'workers'/cell['id']/'STATUS.json'
     if not st.exists() or a.read(st).get('status')!='complete':continue
    p=Path(cell['run_dir'])/'run_manifest.json'
    if not p.exists():continue
    try:m=a.read(p)
    except ValueError:continue
    if m.get('status')=='pass' and m.get('steps')==cell['steps']:yield cp,c,cell
a.completed_candidates=candidates
if __name__=='__main__':raise SystemExit(a.main())
