"""Derive the registrar of a harder-variant campaign at another family offset from
prepare_vt3h_campaign.py (the offset-16 registrar, sha256 ee44ade9...).

Two identity strings change and nothing else, so a campaign at the new offset cannot be confused
with an offset-16 campaign. Without this the two would share every cell id at a scale: the parent
names a cell by scale, world, regime, source, optimizer and learning rate, and none of those differ.

    study   RR-vartrace-v3-harder-depth6_9  ->  RR-vartrace-v3-harder-depth<lo>_<hi>
    prefix  rrvt3h                          ->  rrvt3h<offset>

with lo = 2 + offset // 4 and hi = lo + 3, the query depths vt3h_generate.py --family-offset <offset>
produces. Everything else -- trainer, evaluator, schedule rule, probe set, gate, the learning-rate
lookup out of the design file -- is byte-identical to the parent.

    python -I make_vt3h_offset_registrar.py SRC DST OFFSET

Registered offsets: 32 (DESIGN_VT3H_1P2B_D1013_20261206.json) and 24, its only fallback.
"""
import ast
import hashlib
import io
import sys

PARENT_SHA256 = "ee44ade93f69587535e018195ecddc75677481d40603eedf60a606314a9585bc"
ALLOWED = (24, 32)

src_path, dst_path, offset = sys.argv[1], sys.argv[2], int(sys.argv[3])
if offset not in ALLOWED:
    raise SystemExit("offset %d is not registered (allowed: %s)" % (offset, ", ".join(map(str, ALLOWED))))
raw = io.open(src_path, "rb").read()
if hashlib.sha256(raw).hexdigest() != PARENT_SHA256:
    raise SystemExit("parent registrar is not the registered file: sha256 %s" % hashlib.sha256(raw).hexdigest())
text = raw.decode("utf-8")
lo = 2 + offset // 4
hi = lo + 3
study = "RR-vartrace-v3-harder-depth%d_%d" % (lo, hi)
prefix = "rrvt3h%d" % offset


def replace(old, new):
    global text
    if text.count(old) != 1:
        raise SystemExit("anchor occurs %d times: %r" % (text.count(old), old[:90]))
    text = text.replace(old, new)


replace('"vt3": {"prefix": "rrvt3h", "study": "RR-vartrace-v3-harder-depth6_9",',
        '"vt3": {"prefix": "%s", "study": "%s",' % (prefix, study))

header = '''"""DERIVED REGISTRAR (2026-12-06) -- harder VarTrace coverage variant at family offset %(offset)d, query depth %(lo)d-%(hi)d.

Derived from prepare_vt3h_campaign.py (sha256 %(parent)s)
by make_vt3h_offset_registrar.py. Exactly two identity strings differ from the parent, so a campaign
at this offset can never be mistaken for an offset-16 campaign of the same scale:

    study   RR-vartrace-v3-harder-depth6_9  ->  %(study)s
    prefix  rrvt3h                          ->  %(prefix)s   (cell ids read %(prefix)s-1p2b-w0-anchor_unc-...)

The data it registers is compiled by vt3h_generate.py --family-offset %(offset)d; see
DESIGN_VT3H_1P2B_D1013_20261206.json. The parent's header below still names offset 16: it describes
the parent, not this file. Trainer, evaluator, schedule rule, probe set and gate are unchanged.

Parent docstrings follow.
"""
''' % {"offset": offset, "lo": lo, "hi": hi, "parent": PARENT_SHA256, "study": study, "prefix": prefix}
if not text.startswith('"""'):
    raise SystemExit("source does not start with a module docstring")
text = header + text

if sys.version_info < (3, 12):
    # The parent nests double quotes inside an f-string, which only Python 3.12+ parses.
    raise SystemExit("run this with the Python that runs the registrar (3.12 or later); this is %s"
                     % sys.version.split()[0])
ast.parse(text)
with io.open(dst_path, "w", encoding="utf-8", newline="\n") as f:
    f.write(text)
print("written %s  study=%s prefix=%s sha256=%s"
      % (dst_path, study, prefix, hashlib.sha256(text.encode("utf-8")).hexdigest()))
