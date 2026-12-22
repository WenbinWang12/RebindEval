"""Run from the project root. No weights, network or GPU required."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import transfer_eval as ev
import transfer_audit as task


class TestPostHoc(unittest.TestCase):
    def test_headings(self):
        for header in ('Question 2.', 'Q.', 'Q2)', '## Problem 3.', 'Problem #4:'):
            old,new,cut=task.rescore('#### 7\n'+header+' How much?\n#### 999',ev)
            self.assertTrue(cut)
            for m in old:
                self.assertEqual((old[m],new[m]),('999','7'))
        for text in ('#### 7\nQuestion: Another\n#### 999','Questioning this\n#### 7',
                     'Let Q = 3\n#### 7','The answer is 7'):
            old,new,_=task.rescore(text,ev)
            self.assertEqual(old,new)
            self.assertEqual(old['prediction'],'7')

    def test_draws(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'samples.jsonl'
            q=[dict(gold='7'),dict(gold='90')]
            data=[]
            for i,question in enumerate(q):
                for j in range(8):
                    text='#### '+question['gold']+('\nQ. Foo?\n#### 999' if not j else '')
                    data.append(dict(id=i,draw=j,**question,text=text,truncated=(j==1),**ev.answers(text)))
            def check():
                f.write_text(''.join(json.dumps(r)+'\n' for r in data))
                return task.score_file(f,q,8,[1,2,4,8],ev)
            result=check()
            self.assertEqual(result['counts']['changed_correct_prediction'],2)
            for name in ('all','in_0_22','outside_0_22'):
                r=result['pass_pct'][name]
                self.assertEqual(r['first_only']['1'],100)
                self.assertEqual(r['first_complete']['1'],87.5)
                self.assertEqual(r['frozen']['1'],87.5)
                self.assertEqual(r['frozen']['8'],100)
            data[-1]['gold']='0'
            self.assertRaises(ValueError,check)
            data[-1]=data[0]
            self.assertRaises(ValueError,check)
            data.pop()
            self.assertRaises(ValueError,check)

    def test_receipts(self):
        job={'name':'m','arm':'muon','block':'k0'}
        protocol={'n':8,'questions':1319}
        valid=dict(job,**protocol,count=10552)
        task.check_receipt(valid,job,protocol)
        for key in valid:
            self.assertRaises(ValueError,task.check_receipt,{k:v for k,v in valid.items() if k!=key},job,protocol)
        self.assertRaises(ValueError,task.check_receipt,dict(valid,n=8.0),job,protocol)

    def test_one_cohort(self):
        import transfer as api
        from unittest.mock import patch
        q=[dict(gold='7'),dict(gold='90')]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            plan=api.design()
            group='vartrace_300m_p1'
            names=plan['groups'][group]
            plan.update(questions=2,jobs={k:plan['jobs'][k] for k in names},groups={group:names})
            path=root/'protocol.json'
            ev.save(path,plan)
            for name,job in plan['jobs'].items():
                folder=root/'runs'/name
                folder.mkdir(parents=True)
                cfg=folder/'config.json'
                ev.save(cfg,dict(job=job,gpu='mock',torch='test',transformers='test',dtype='bf16',
                     weights_sha256=job['source']['sha256']['model.safetensors'],protocol_sha256=ev.sha(path)))
                records=folder/'samples.jsonl'
                with records.open('w') as fh:
                    for i,item in enumerate(q):
                        for d in range(8):
                            text='#### '+item['gold']
                            if job['arm']=='muon' and not d:
                                text+='\nQ. Foo?\n#### 3'
                            print(json.dumps(dict(**item,id=i,draw=d,text=text,truncated=False,**ev.answers(text))),file=fh)
                ev.save(folder/'COMPLETE.json',dict(name=name,block=job['block'],arm=job['arm'],questions=2,
                             n=8,count=16,samples_sha256=ev.sha(records),config_sha256=ev.sha(cfg)))
            with patch.object(api,'frozen',return_value=plan),patch.object(api,'check_source'), \
                 patch.object(api.replay,'verify_inputs'),patch.object(ev,'questions',return_value=q):
                r=task.audit(root,api)
                self.assertEqual(len(r['blocks']),2)
                for row in r['blocks'].values():
                    self.assertTrue(row['matching_environment'])
                    gap=row['muon_minus_adamw_pp']['all']
                    self.assertEqual(gap['frozen']['1'],-12.5)
                    self.assertEqual(gap['first_only']['1'],0.0)
                records.write_text('bad')
                self.assertRaises(ValueError,task.audit,root,api)

    def test_pass(self):
        from itertools import combinations
        for c in range(9):
            for k in range(1,9):
                outcomes=list(combinations(range(8),k))
                expected=sum(min(x)<c for x in outcomes)/len(outcomes)
                self.assertAlmostEqual(task.pass_rate([c],8,k),100*expected)


if __name__=='__main__':
    unittest.main()
