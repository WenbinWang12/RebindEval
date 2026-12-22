"""Offline audit of frozen transfer runs. Leaves the run and its scoring protocol intact."""
import argparse
from collections import Counter
from fractions import Fraction
import json
from math import comb
from pathlib import Path
import re

# This is a post-hoc sensitivity measure. Keep the frozen scorer's existing
# Question: / Problem: / Q: handling and add common non-colon continuations.
NEXT_EXTRA = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:(?:question|problem|q)[ \t]*"
    r"(?:#?[0-9]+[ \t]*[.)：:]|[.：]))(?=[ \t]|$)")


def require(test, message):
    if not test:
        raise ValueError(message)


def rescore(text, ev):
    old = ev.answers(text)
    first = NEXT_EXTRA.split(text, maxsplit=1)[0]
    return old, ev.answers(first), first != text


def pass_rate(counts, n, k):
    return 100 * sum(1 - comb(n-c, k) / comb(n, k) for c in counts) / len(counts)


def score_file(path, questions, n, ks, ev):
    seen = set()
    counters = Counter()
    counts = {k: [0] * len(questions) for k in ('frozen', 'first_only', 'first_complete')}
    with path.open(encoding='utf-8') as fh:
        for line in fh:
            r = json.loads(line)
            i, j = r['id'], r['draw']
            require(type(i) is int and type(j) is int and 0 <= i < len(questions) and 0 <= j < n
                    and (i, j) not in seen and type(r['truncated']) is bool, f'Bad draw {i}, {j}')
            seen.add((i,j))
            gold = questions[i]['gold']
            before, after, cut = rescore(r['text'], ev)
            require(gold == r['gold'] and all(r[k]==v for k,v in before.items()), f'Bad score {i}, {j}')
            counters['extra_header'] += cut
            counters['changed_prediction'] += before['prediction'] != after['prediction']
            for k in before:
                counters['changed_correct_' + k] += (before[k] == gold) != (after[k] == gold)
            counters['truncated'] += r['truncated']
            counters['initial_header'] += bool(ev.NEXT.match(r['text'].lstrip()))
            counters['boxed_unparsed'] += '\\boxed' in r['text'] and before['prediction'] is None
            counters['parse_failed'] += before['prediction'] is None
            counters['multiple_markers'] += r['text'].count('####') > 1
            counts['frozen'][i] += before['prediction'] == gold
            counts['first_only'][i] += after['prediction'] == gold
            counts['first_complete'][i] += after['prediction'] == gold and not r['truncated']
    require(len(seen)==n*len(questions), f'Missing samples in {path}')
    masks = {'all': list(range(len(questions))), 'in_0_22': [], 'outside_0_22': []}
    for i,q in enumerate(questions):
        v=Fraction(q['gold'])
        masks['in_0_22' if v.denominator==1 and 0<=v<=22 else 'outside_0_22'].append(i)
    rates={name:{m:{str(k):pass_rate([v[i] for i in ix],n,k) for k in ks}
                 for m,v in counts.items()} for name,ix in masks.items() if ix}
    return dict(samples=len(seen), counts=dict(counters), pass_pct=rates)


def check_receipt(receipt,job,protocol):
    expected={k: job[k] for k in ('name','arm','block')}
    expected.update(n=protocol['n'],questions=protocol['questions'],count=protocol['n']*protocol['questions'])
    require(all(type(receipt.get(k)) is type(v) and receipt[k]==v for k,v in expected.items()),
            f"Missing or incorrect run receipt for {job['name']}")


def audit(root, api, extended=False):
    ev=api.ev
    if extended:
        if __package__:
            from . import transfer_extend
        else:
            import transfer_extend
        protocol=transfer_extend.frozen(root,audit=True)[0]
    else:
        protocol=api.frozen(root)
    questions=ev.questions(root)
    require(len(questions)==protocol['questions'], 'Official test count changed')
    protocol_hash=ev.sha(root/'protocol.json')
    models={}
    environments=set()
    if not extended:
        api.replay.verify_inputs(root)
    for name,job in protocol['jobs'].items():
        folder=root/'runs'/name
        cfg=api.read(folder/'config.json')
        done=api.read(folder/'COMPLETE.json')
        check_receipt(done,job,protocol)
        require(done['name']==name and done['config_sha256']==ev.sha(folder/'config.json')
                and done['samples_sha256']==ev.sha(folder/'samples.jsonl')
                and done['count']==protocol['n']*protocol['questions']
                and cfg['job']==job and cfg['protocol_sha256']==protocol_hash
                and cfg['dtype']=='bf16' and not (folder/'FAILED.json').exists(), f'Bad receipt {name}')
        env=tuple(cfg[k] for k in ('gpu','torch','transformers','dtype'))
        environments.add(env)
        if job['kind']=='replay':
            replay=root/'replay'/(job['block']+'_'+job['arm'])
            record=api.read(replay/'VERIFIED.json')
            api.replay._check_run(replay,job['block'],job['arm'])
            require(record['block']==job['block'] and record['optimizer']==job['arm']
                    and record['step']==682 and record['weights_sha256']==cfg['weights_sha256']
                    ==ev.sha(replay/'weights0682.pt'), f'Replay mismatch {name}')
        elif job['kind']=='published':
            api.check_source(root,job)
            require(cfg['weights_sha256']==job['source']['sha256']['model.safetensors'],name)
        else:
            require(job['kind']=='smol3b_base'
                    and cfg['base_index_sha256']==ev.sha(api.local_source(root,job)/'model.safetensors.index.json'),name)
        models[name]=dict(environment=env, **score_file(folder/'samples.jsonl', questions,
                                                       protocol['n'],protocol['ks'],ev))
    blocks={}
    for g,names in protocol['groups'].items():
        for block,arms in api.report.design(api.cohort(protocol,names)).items():
            a,m=[models[arms[k]] for k in ('adamw','muon')]
            delta={}
            for subset,variants in m['pass_pct'].items():
                delta[subset]={rule:{k:v-a['pass_pct'][subset][rule][k] for k,v in scores.items()}
                               for rule,scores in variants.items()}
            blocks[g+'/'+block]=dict(matching_environment=a['environment']==m['environment'],
                                      muon_minus_adamw_pp=delta)
    return dict(protocol=protocol_hash, environments=sorted(environments),
                uniform_environment=len(environments)==1,models=models,blocks=blocks)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--extended',action='store_true',help='Audit only the 48 new VarTrace states')
    a=p.parse_args()
    if __package__:
        from . import transfer
    else:
        import transfer
    print(json.dumps(audit(a.root.resolve(),transfer,a.extended),indent=2,allow_nan=False))
