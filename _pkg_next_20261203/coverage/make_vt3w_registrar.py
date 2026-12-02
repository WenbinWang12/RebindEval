"""Derive prepare_vt3w_campaign.py from the 4-scale registrar prepare_b2_vt2_campaign.py.

Tranche A -- the 130M coverage top-up -- adds blocks to the *registered* v3 coverage study, so the
study string and the cell-id prefix must NOT change: these cells belong in the same analysis as
worlds 0-2. The only thing that changes is which worlds are enumerated.

    for world in range(3)   ->   for world in WORLDS      (--worlds 3,4,5)

The published registrar hardcodes `range(3)`, and the original study's own registrar
(prepare_vt3_campaign.py) additionally hardcodes ROOT to the OSU path and the M-source learning
rates. This derivation takes the 4-scale one because it reads learning rates out of the design file
per scale and source, which is what keeps the A-source and M-source rates from being crossed.

`export=(world == 0)` is left exactly as it stands: world 0 was already exported for the dW spectra,
so for worlds 3-5 it is correctly False throughout.

    python -I make_vt3w_registrar.py SRC DST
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


replace('    ap.add_argument("--smoke-tag", default="")',
        '    ap.add_argument("--smoke-tag", default="")\n'
        '    ap.add_argument("--worlds", default="0,1,2",\n'
        '                    help="comma-separated world indices for MAIN; the registered study is '
        '0,1,2 and the 130M top-up is 3,4,5")')

replace('''            for block in REGIMES:
                for world in range(3):''',
        '''            worlds = [int(w) for w in args.worlds.split(",") if w != ""]
            if len(set(worlds)) != len(worlds):
                raise SystemExit("--worlds repeats a world: %r" % args.worlds)
            for block in REGIMES:
                for world in worlds:''')

# Record the world set in the campaign so a reader can tell at a glance which blocks it holds.
replace('        extra_top = {"lrs": lrs}',
        '        extra_top = {"lrs": lrs, "worlds": [int(w) for w in args.worlds.split(",") if w != ""]}')

# The published registrar assumes rotation == world and one global order seed, which holds only for
# worlds 0-2. The top-up worlds deliberately break both: w3 is rotation 3 seed 20261022, while w4
# and w5 are rotations 0 and 1 at seed 20261021, mirroring the main experiment's (rotation x seed)
# block structure. Take both from the manifest the data was compiled with instead of inferring them.
# This is a strict generalization: for worlds 0-2 the manifest says rotation == world and seed ==
# 20261022, so every existing campaign registers byte-identically.
replace('''    def add(data, man, cid, unit, source, opt, lr, rotation, steps, eval_steps, **extra):
        key = f"schedule_k{rotation}_s{SEED}"''',
        '''    def add(data, man, cid, unit, source, opt, lr, rotation, steps, eval_steps, seed=SEED, **extra):
        key = f"schedule_k{rotation}_s{seed}"''')

replace('"rotation": rotation, "order_seed": SEED,',
        '"rotation": rotation, "order_seed": seed,')

replace('''            return add(data, man, cid, unit, s, opt, lrs[opt], world, steps, eval_steps, world=world, regime=regime,''',
        '''            return add(data, man, cid, unit, s, opt, lrs[opt], man["design"]["rotation"], steps,
                       eval_steps, seed=man["design"]["order_seed"], world=world, regime=regime,''')

header = '''"""DERIVED REGISTRAR (2026-12-03) -- v3 coverage study, selectable worlds.

Derived from prepare_b2_vt2_campaign.py by make_vt3w_registrar.py. One behavioural change: MAIN
enumerates the worlds given by --worlds instead of the hardcoded range(3).

The study string and the cell-id prefix are deliberately UNCHANGED. These cells are more blocks of
the registered RR-vartrace-v3-coverage study, not a new study, and they must fall in the same
analysis as worlds 0-2.

Cell ids already carry the world (rrvt3-130m-w3-anchor_cov-...), so worlds 3-5 cannot collide with
the existing worlds 0-2 cells.

NOTE ON ANALYSIS: vt3_analyze.py takes a single --campaign, so a 6-world reading needs all six
worlds' cells visible in one campaign and one rescore tree. Use merge_vt3_campaigns.py to build that
view from the existing worlds 0-2 campaign and the worlds 3-5 campaign; it copies nothing and
rewrites no registered file.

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
