"""CPU-only graph identity and actual BuilderV2 checks; never runs a campaign cell."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--campaign', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--limit-rows', type=int, default=0, help='0 checks every registered M/G1/G2 row')
    args = ap.parse_args()
    if args.limit_rows < 0:
        ap.error('limit must be nonnegative')
    if args.out.exists():
        raise FileExistsError(args.out)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    campaign = json.loads(args.campaign.read_text())
    for item in campaign['code_files'] + campaign['data_files']:
        if hashlib.sha256(Path(item['path']).read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Frozen input differs: ' + item['path'])
    root = Path(campaign['root'])
    sys.path[:0] = [str(root/'scripts/rr_surface_v3_20261021'), str(root/'Muon_Rare_Composition_Pilot_v1'), str(root/'iGSM_legacy_a1ed1d0')]
    import networkx
    from surface_compile_v3 import BuilderV2
    from rrpilot.program import graph_hash
    plan = json.loads((Path(campaign['data_root'])/'eval_plan.json').read_text())
    builder = BuilderV2(root, plan)
    result = {'checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(), 'networkx':networkx.__version__, 'networkx_path':networkx.__file__, 'campaign_sha256':hashlib.sha256(args.campaign.read_bytes()).hexdigest(), 'scope':'CPU graph hash and full BuilderV2 reconstruction; no model/evaluation/cell attempt', 'limit_rows':args.limit_rows, 'panels':{}, 'failures':[]}
    for name in ('M','G1','G2'):
        info = campaign['probes'][name]
        probe = Path(info['path'])
        assert hashlib.sha256(probe.read_bytes()).hexdigest() == info['sha256']
        rows = [json.loads(line) for line in probe.read_text().splitlines() if line.strip()]
        assert len(rows) == info['rows']
        if args.limit_rows:
            rows = rows[:args.limit_rows]
        count = {'rows':len(rows), 'stored_numeric_hash_matches':0, 'builder_pass':0}
        for row in rows:
            stored = row['source_record']['program']
            actual = graph_hash(stored, with_values=True)
            match = actual == stored['numeric_graph_hash'] == row['numeric_graph_hash']
            count['stored_numeric_hash_matches'] += int(match)
            failure = {'panel':name, 'id':row['id'], 'stored_hash':stored['numeric_graph_hash'], 'recomputed_hash':actual}
            try:
                builder.build(row)
                count['builder_pass'] += 1
            except Exception as exc:
                failure['builder_error'] = type(exc).__name__ + ': ' + str(exc)
            if not match or 'builder_error' in failure:
                result['failures'].append(failure)
        result['panels'][name] = count
        print(name, count, flush=True)
    result['status'] = 'PASS' if not result['failures'] else 'FAIL'
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(result['status'], 'failures', len(result['failures']), flush=True)
    raise SystemExit(0 if result['status'] == 'PASS' else 1)


if __name__ == '__main__':
    main()
