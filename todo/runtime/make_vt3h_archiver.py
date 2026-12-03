"""Derive archive_vt3h_checkpoints.py from archive_h100x_checkpoints.py for the A100.

WHY A DERIVATION AND NOT A NEW SCRIPT. The H100X archiver is the project's tested upload path: it
splits a checkpoint into bounded parts, pins every part's verification to an immutable HF revision,
reads the manifest back independently, and refuses to mark a cell done until all of that holds.
That refusal machinery is the whole reason it is safe to delete a local checkpoint afterwards.
Rewriting it would mean rewriting the one thing that makes deletion safe, so instead five
campaign-specific facts are substituted and nothing else moves.

WHAT CHANGES

  1. Which campaigns it discovers. The H100X archiver hardcodes reports/RR_E4F_20261121, a
     four-deep glob, host class h100x, and an E4F stage filter. The VT3H grid lives at
     reports/RR_VT3H_20261203/main_<size>_<source>/CAMPAIGN.json, one level deep, on host class
     a100, and has no E4F stage.
  2. Schema strings, so a VT3H receipt can never be mistaken for an H100X one or vice versa.
  3. host_class, h100x -> a100.
  4. The registration identity carried in the manifest. E4F identifies a cell by (task, stage,
     block); VT3H has none of those, so it carries (study, size, world, regime, source, optimizer)
     read from the cell itself. The *check* is kept: the manifest must still agree with the
     campaign, it just agrees about different fields.
  5. ENDPOINT stays https://hf-mirror.com. The A100 cannot reach huggingface.co at all (verified:
     connect timeout), while the mirror's write API answers 401 unauthenticated, so the mirror is
     not a preference here but the only route.

WHAT DOES NOT CHANGE: part sizing, the retry and rate-limit handling, preupload/commit, remote
part evidence, manifest readback, the off-host receipt, and every raise in verify_cell_receipt.

Deletion is NOT part of this file and never will be. The archiver asserts
`local_checkpoints_retained` in its receipt, and that assertion must be true when it is written.
prune_archived_checkpoints.py is the separate step that deletes, and it re-verifies the receipt
before touching a byte.

    python -I make_vt3h_archiver.py SRC DST
"""
import ast
import io
import sys

src_path, dst_path = sys.argv[1:3]
text = io.open(src_path, encoding="utf-8", newline="").read()


def replace(old, new, count=1):
    global text
    if text.count(old) != count:
        raise SystemExit("anchor occurs %d times, expected %d: %r"
                         % (text.count(old), count, old[:100]))
    text = text.replace(old, new)


# 1. discovery -------------------------------------------------------------------------------
replace('''    base = Path(root) / 'reports/RR_E4F_20261121'
    paths = set(base.glob('*/*/*/*/CAMPAIGN.json'))
    for cp in sorted(paths):
        campaign = read(cp)
        stage = campaign.get('e4f', {}).get('stage', '')
        if (set(campaign.get('hosts', {})) != {'h100x'}
                or not (stage == 'components' or stage.startswith('spectral'))
                or any('smoke' in p.lower() for p in cp.relative_to(base).parts)):
            continue''',
        '''    base = Path(root) / 'reports/RR_VT3H_20261203'
    paths = set(base.glob('*/CAMPAIGN.json'))
    for cp in sorted(paths):
        campaign = read(cp)
        # Smoke checkpoints are excluded by the same operator instruction that excluded them on
        # H100X; a voided registration under _failed_* is excluded for the stronger reason that it
        # is not a registration at all any more.
        if (set(campaign.get('hosts', {})) != {'a100'}
                or campaign.get('phase') != 'MAIN'
                or any(p.lower().startswith(('smoke', '_failed'))
                       for p in cp.relative_to(base).parts)):
            continue''')

# 2 & 3 & 4. manifest identity ---------------------------------------------------------------
replace('''    return {'schema': 'h100x-checkpoint-archive-v1', 'host_class': 'h100x',
            'campaign_sha256': sha(campaign_path), 'cell': cell['id'], 'step': cell['steps'],
            'task': campaign.get('e4f', {}).get('task'), 'size': campaign.get('size'),
            'stage': campaign.get('e4f', {}).get('stage'), 'block': campaign.get('e4f', {}).get('block'),''',
        '''    return {'schema': 'vt3h-checkpoint-archive-v1', 'host_class': 'a100',
            'campaign_sha256': sha(campaign_path), 'cell': cell['id'], 'step': cell['steps'],
            'study': campaign.get('study'), 'size': campaign.get('size'),
            'world': cell.get('world'), 'regime': cell.get('regime'),
            'source': cell.get('source'), 'optimizer': cell.get('optimizer'),''')

replace("""    if (receipt.get('schema') != 'h100x-checkpoint-archive-receipt-v1'""",
        """    if (receipt.get('schema') != 'vt3h-checkpoint-archive-receipt-v1'""")

replace("""            or manifest.get('schema') != 'h100x-checkpoint-archive-v1'""",
        """            or manifest.get('schema') != 'vt3h-checkpoint-archive-v1'""")

replace("""            or manifest.get('step') != cell['steps'] or manifest.get('host_class') != 'h100x'""",
        """            or manifest.get('step') != cell['steps'] or manifest.get('host_class') != 'a100'""")

# The identity check is kept, over the fields VT3H actually has. world/regime/source/optimizer come
# from the cell, study/size from the campaign; all six must match or the manifest is rejected.
replace('''    for field in ('task', 'stage', 'block'):
        if manifest.get(field) != campaign.get('e4f', {}).get(field):
            raise ValueError('Checkpoint manifest registration identity differs')''',
        '''    for field in ('study', 'size'):
        if manifest.get(field) != campaign.get(field):
            raise ValueError('Checkpoint manifest registration identity differs')
    for field in ('world', 'regime', 'source', 'optimizer'):
        if manifest.get(field) != cell.get(field):
            raise ValueError('Checkpoint manifest cell identity differs')''')

# The receipt schema string is also written when the receipt is built.
replace("""'schema': 'h100x-checkpoint-archive-receipt-v1'""",
        """'schema': 'vt3h-checkpoint-archive-receipt-v1'""")

header = '''"""DERIVED (2026-12-03) -- the H100X checkpoint archiver, pointed at the A100 VT3H grid.

Derived from archive_h100x_checkpoints.py by make_vt3h_archiver.py. Five campaign-specific facts
are substituted -- which campaigns it discovers, the schema strings, host_class, the registration
identity fields, and nothing else. All of the upload, retry, part-verification, manifest-readback
and receipt machinery is the original's, because that machinery is what makes it safe to delete a
local checkpoint afterwards.

This file NEVER deletes. Its receipt asserts local_checkpoints_retained and that must be true when
written. prune_archived_checkpoints.py deletes, and re-verifies this receipt first.

ENDPOINT is https://hf-mirror.com because the A100 cannot reach huggingface.co at all (connect
timeout, verified 2026-12-03); the mirror's write API answers 401 unauthenticated. Authentication
is supplied only through the process environment, never written to a file.

Original docstring follows.
"""
'''
if not text.startswith('"""'):
    raise SystemExit("source does not start with a module docstring")
text = header + text

ast.parse(text)
with io.open(dst_path, "w", encoding="utf-8", newline="\n") as f:
    f.write(text)
print("written %s" % dst_path)
