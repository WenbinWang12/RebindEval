"""Ensure coverage discovery cannot archive smoke or unrelated host/study data."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import archive_vt3h_h100x_20261205 as a
class CoverageArchiveTests(unittest.TestCase):
 def test_discovery_excludes_other_scope_and_incomplete_training(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);base=root/'reports/RR_VT3H_H100X_20261205'
   cases=[('main_good','MAIN','h100x','RR-vartrace-v3-harder-depth6_9','pass',682),('smoke_h100x','SMOKE','h100x','RR-vartrace-v3-harder-depth6_9','pass',682),('main_wrong_host','MAIN','h100','RR-vartrace-v3-harder-depth6_9','pass',682),('main_wrong_study','MAIN','h100x','RR-vartrace-v3-harder','pass',682),('main_partial','MAIN','h100x','RR-vartrace-v3-harder-depth6_9','pass',681),('main_failed','MAIN','h100x','RR-vartrace-v3-harder-depth6_9','fail',682)]
   for name,phase,host,study,status,steps in cases:
    run=root/'runs'/name;run.mkdir(parents=True);(run/'run_manifest.json').write_text(json.dumps({'status':status,'steps':steps}))
    cp=base/name/'CAMPAIGN.json';cp.parent.mkdir(parents=True);cp.write_text(json.dumps({'phase':phase,'hosts':{host:{}},'study':study,'cells':[{'id':name,'run_dir':str(run),'steps':682}]}))
   self.assertEqual([cell['id'] for _,_,cell in a.completed_candidates(root)],['main_good'])
 def test_archive_identity_contains_coverage_factors(self):
  with tempfile.TemporaryDirectory() as td:
   run=Path(td);(run/'checkpoint-0682.pt').write_bytes(b'test full state');(run/'run_manifest.json').write_text('{}');cp=run/'CAMPAIGN.json';cp.write_text('{}')
   cell={'id':'case','run_dir':str(run),'steps':682,'world':4,'regime':'perm_unc','source':'A','optimizer':'muon'}
   camp={'study':'RR-vartrace-v3-harder-depth6_9','task':'vartrace','size':'130m'}
   with patch.object(a,'expected_aliases',return_value=({'recipe_hash':'r','data_hash':'d','source_manifest':'s'},{'checkpoint-0682.pt':a.sha(run/'checkpoint-0682.pt')})):
    m=a.checkpoint_aliases(cp,camp,cell)
   self.assertEqual(m['schema'],'vt3h-h100x-checkpoint-archive-v1')
   for k in ['study','task','size']:self.assertEqual(m[k],camp[k])
   for k in ['world','regime','source','optimizer']:self.assertEqual(m[k],cell[k])
   self.assertNotIn('stage',m)
if __name__=='__main__':unittest.main()
