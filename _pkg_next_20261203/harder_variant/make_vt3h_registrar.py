"""Derive prepare_vt3h_campaign.py from the 4-scale registrar prepare_b2_vt2_campaign.py.

Two identity strings change and nothing else, so the harder-variant campaigns cannot be confused
with the registered v3 coverage campaigns in any report directory, cell id or results file:

    study   RR-vartrace-v3-coverage  ->  RR-vartrace-v3-harder-depth6_9
    prefix  rrvt3                    ->  rrvt3h

Everything else -- the trainer, the evaluator, the schedule rule, the probe set, the gate, the
learning-rate lookup out of the design file -- is byte-identical to the registrar that produced the
published 4-scale VT3 campaigns.

    python -I make_vt3h_registrar.py SRC DST
"""
import ast
import io
import sys

src_path, dst_path = sys.argv[1:3]
text = io.open(src_path, encoding="utf-8", newline="").read()


def replace(old, new):
    global text
    if text.count(old) != 1:
        raise SystemExit("anchor occurs %d times: %r" % (text.count(old), old[:90]))
    text = text.replace(old, new)


replace('"vt3": {"prefix": "rrvt3", "study": "RR-vartrace-v3-coverage",',
        '"vt3": {"prefix": "rrvt3h", "study": "RR-vartrace-v3-harder-depth6_9",')

# The vt3 branch builds its cell id from a hardcoded literal rather than from task["prefix"], so
# changing the table alone leaves cell ids reading "rrvt3-...". Both must move together or the
# harder cells are indistinguishable from the registered coverage cells by id.
replace('cid = f"rrvt3-{tag}-{smoke}w{world}-{regime}-{s}-{opt}-lr{lr_tag(lrs[opt])}"',
        'cid = f"{task[\"prefix\"]}-{tag}-{smoke}w{world}-{regime}-{s}-{opt}-lr{lr_tag(lrs[opt])}"')

# A PILOT phase: the single cell pair the registered pilot gate needs, world 0 / anchor_unc, both
# optimizers, one source per campaign. MAIN cannot stand in for it -- MAIN emits all 24 cells of a
# source, and its first unit is anchor_cov (REGIMES puts the cov block first), not anchor_unc.
# gate_vt2.py treats any phase that is not SMOKE as needing a passed smoke, so PILOT gates like MAIN
# with no change to the gate.
replace('    ap.add_argument("--phase", choices=("SMOKE", "GRID", "GRIDX", "MAIN"), required=True)',
        '    ap.add_argument("--phase", choices=("SMOKE", "PILOT", "GRID", "GRIDX", "MAIN"), required=True)')

replace('        assert args.phase in ("SMOKE", "MAIN") and len(wanted) == 1',
        '        assert args.phase in ("SMOKE", "PILOT", "MAIN") and len(wanted) == 1')

replace('''        if args.phase == "SMOKE":
            units.append({"id": "smoke", "launch_order": 0,
                          "cells": [vt3(0, "perm_cov", o, "smoke", 4, [2, 4]) for o in ("adamw", "muon")]})
        else:''',
        '''        if args.phase == "SMOKE":
            units.append({"id": "smoke", "launch_order": 0,
                          "cells": [vt3(0, "perm_cov", o, "smoke", 4, [2, 4]) for o in ("adamw", "muon")]})
        elif args.phase == "PILOT":
            units.append({"id": "w0-anchor_unc", "launch_order": 0,
                          "cells": [vt3(0, "anchor_unc", o, "w0-anchor_unc", lr_role="main")
                                    for o in ("adamw", "muon")]})
        else:''')

header = '''"""DERIVED REGISTRAR (2026-12-03) -- harder VarTrace coverage variant, query depth 6-9.

Derived from prepare_b2_vt2_campaign.py by make_vt3h_registrar.py. Exactly two identity strings
differ, so a harder-variant campaign can never be mistaken for a registered v3 coverage campaign:

    study   RR-vartrace-v3-coverage  ->  RR-vartrace-v3-harder-depth6_9
    prefix  rrvt3                    ->  rrvt3h   (so cell ids read rrvt3h-300m-w0-anchor_unc-...)

The data it registers is compiled by vt3h_generate.py --family-offset 16; see
scripts/rr_vartrace_v3_harder_20261203/RUNTIME_PROVENANCE.json and DESIGN_VT3H_20261203.json.
The trainer, evaluator, schedule rule, probe set and gate are unchanged.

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
