"""Register the five unfinished corrected H6 cells for this H100X host."""
import copy
import datetime
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys


BASE = Path('/gemini/user/private')
ROOT = BASE / 'RebindEval-frozen/e1x4_1p2b_h100x_20261205'
REPORTS = ROOT / 'reports/RR_E1X4_H100X_REV3_20261207'
ORIGINAL = REPORTS / 'main_e1x4_spectral/CAMPAIGN.json'
REPORT = REPORTS / 'main_e1x4_spectral_rev4_20261211'
RUNS = BASE / 'RebindEval-runs/e1x4_rev4_20261211/e1x4_spectral/main'
REPO = Path(__file__).resolve().parents[2]
DECISION = REPO / 'analysis/igsm_1p2b_spectral_run_20261211/E4F_SPECTRAL_LR_DECISION.json'
DECISION_SHA256 = '0dbd8fea3791156e9ee2994d3ebf63382d7707e964d86e249129f3ed908ae5a6'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def entry(path):
    return {'path': str(path), 'sha256': sha(path)}


def verify_complete(campaign, cell, campaign_hash, status):
    assert status['campaign_sha256'] == campaign_hash and status['cell'] == cell['id']
    assert len(cell['eval_steps']) == 14 and cell['eval_steps'][-1] == 2728
    for step in cell['eval_steps']:
        folder = Path(campaign['eval_root']) / cell['id'] / f'step{step:04d}'
        evaluation = read(folder / 'COMPLETE.json')
        assert (evaluation['status'], evaluation['cell'], evaluation['step'], evaluation['campaign_sha256']) == (
            'pass', cell['id'], step, campaign_hash)
        suffixes = ['.jsonl', '_SUMMARY.json']
        if step == cell['eval_steps'][0]:
            suffixes.append('_BATCH_CHECK.json')
        assert {row['name'] for row in evaluation['files']} == {
            f'{panel}{suffix}' for panel in ('M', 'G1', 'G2') for suffix in suffixes}
        for row in evaluation['files']:
            assert sha(folder / row['name']) == row['sha256']


def main():
    assert not REPORT.exists() and not RUNS.exists(), 'Continuation already prepared'
    assert sha(DECISION) == DECISION_SHA256
    decision = read(DECISION)
    assert (decision['schema'], decision['task'], decision['size'], decision['block']) == (
        'e4f-spectral-lr-decision', 'igsm', '1.2b', 'k0-o22')
    assert decision['complete'] and not decision['unresolved']
    rates = {key: value['best_lr'] for key, value in decision['decision'].items() if value['final']}
    assert rates == {'A/spectral_p05': 1e-4, 'A/spectral_p1': 1e-4,
                     'M/spectral_p05': 3e-5, 'M/spectral_p1': 3e-5}
    original = read(ORIGINAL)
    original_hash = sha(ORIGINAL)
    assert len(original['cells']) == 8 and len(original['units']) == 8
    for row in original['code_files'] + original['data_files']:
        assert sha(row['path']) == row['sha256'], row['path']
    gpus = [int(i) for i in subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader,nounits'],
        text=True).splitlines()]
    assert gpus
    retained, remaining, units = [], [], []
    for old_cell in original['cells']:
        key = f"{old_cell['source']}/{old_cell['arm']}"
        rate = rates[key]
        status_path = ORIGINAL.parent / 'workers' / old_cell['id'] / 'STATUS.json'
        status = read(status_path) if status_path.is_file() else {}
        if status.get('status') == 'complete':
            assert old_cell['main_lr'] == rate
            verify_complete(original, old_cell, original_hash, status)
            retained.append(old_cell['id'])
            continue
        cell = copy.deepcopy(old_cell)
        if cell['main_lr'] != rate:
            assert key == 'M/spectral_p1' and cell['main_lr'] == 1e-4
            cell['main_lr'] = rate
            cell['id'] = cell['id'].replace('-lr1e-4-', '-lr3e-5-')
            assert cell['id'] != old_cell['id']
        cell['run_dir'] = str(RUNS / cell['id'])
        remaining.append(cell)
        units.append({'id': cell['unit'], 'cells': [cell['id']], 'launch_order': len(units)})
    assert len(retained) == 3 and len(remaining) == 5
    assert sum(cell['id'].startswith('rrsurf-e1x4-1.2b-M-spectral_p1-lr3e-5-') for cell in remaining) == 2
    campaign = copy.deepcopy(original)
    campaign.update(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    report_root=str(REPORT), eval_root=str(REPORT / 'evaluations'),
                    run_root=str(RUNS), gate_path=str(REPORT / 'EXECUTION_GATE.json'),
                    units=units, cells=remaining, spectral_lr_decision=entry(DECISION), lr_table=rates)
    campaign['hosts']['h100x'].update(hostname=socket.gethostname(), gpus=gpus, python=sys.executable)
    campaign['data_files'] = [row for row in campaign['data_files'] if row != original['spectral_lr_decision']]
    assert len(campaign['data_files']) == len(original['data_files']) - 1
    campaign['data_files'].append(entry(DECISION))
    campaign['code_files'].append(entry(Path(__file__).resolve()))
    campaign['continuation'] = {'original_campaign': entry(ORIGINAL),
                                'retained_completed_cells': retained}
    REPORT.mkdir()
    RUNS.mkdir(parents=True)
    path = REPORT / 'CAMPAIGN.json'
    path.write_text(json.dumps(campaign, indent=2) + '\n')
    print(json.dumps({'campaign': entry(path), 'retained': retained,
                      'new_cells': [cell['id'] for cell in remaining], 'host': campaign['hosts']['h100x']}))


if __name__ == '__main__':
    main()
