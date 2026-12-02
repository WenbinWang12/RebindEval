"""Derive vt3_analyze_at.py from vt3_analyze.py: read the 2x2 at a chosen step.

WHY THIS EXISTS. Route A of AMENDMENT_VT3H_20261203.md reads the already-evaluated v3 cells at an
earlier step, where Rebind sits inside the 30-70% band instead of against the ceiling. The
published analyzer cannot do that: it fixes `final = max(c["eval_steps"])` and has no step
argument, so every reading it produces is at step 682. An earlier claim that "vt3_analyze.py is
run unmodified on both routes" was therefore wrong for Route A, and this file is the correction.

WHAT CHANGES, AND WHAT DOES NOT. Exactly one behaviour changes: which checkpoint is treated as the
reading point. The estimator is untouched -- the same log-odds with the +0.5 correction, the same
family-within-world and hierarchical bootstraps with the same seeds, the same I_P / I_C / PxC
decomposition, and the same pre-registered equivalence margin EQUIV = 0.29. So the distinction to
state in the paper is precise: *the estimator is unchanged; the step it is applied to is a
registered choice.* It is not the unmodified script, and calling it that would be false.

SAFETY. --step is validated against every cell's own eval_steps, so a step that was not evaluated
for some cell is refused rather than silently dropping that cell and changing which worlds or
regimes enter the reading. With no --step the file is behaviourally identical to the original, and
that is checked by running both on the same campaign and diffing the output.

    python -I make_vt3_step_analyzer.py SRC DST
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


replace('    ap.add_argument("--out", type=Path, required=True)',
        '    ap.add_argument("--out", type=Path, required=True)\n'
        '    ap.add_argument("--step", type=int, default=None,\n'
        '                    help="read the 2x2 at this step instead of each cell\'s final step. "\n'
        '                         "The estimator is unchanged; only the checkpoint moves. Must be "\n'
        '                         "an evaluated step of EVERY cell, or the run is refused.")')

# Validate before any cell is read, so a bad step cannot silently drop cells.
replace('''    acc, counts, meta, missing = {}, {}, {}, []''',
        '''    if a.step is not None:
        bad = [c["id"] for c in camp["cells"] if a.step not in c["eval_steps"]]
        if bad:
            raise SystemExit(
                "--step %d is not an evaluated step of %d cell(s), e.g. %s. Reading it would drop "
                "those cells and silently change which worlds and regimes enter the reading."
                % (a.step, len(bad), ", ".join(bad[:3])))
        print("reading at step %d (registered choice); estimator unchanged" % a.step)
    acc, counts, meta, missing = {}, {}, {}, []''')

replace('        final = max(c["eval_steps"])',
        '        final = max(c["eval_steps"]) if a.step is None else a.step')

# Only steps up to the reading point exist "before" it; keep AUC honest by not letting it run past
# the step the headline is read at.
replace('''        if metric == "auc_valid":''',
        '''        if metric == "auc_valid":
            st = [s for s in st if a.step is None or s <= a.step]''')

# The headings say "at the final step". When --step moves the reading point that is simply false,
# and this text goes into the paper, so relabel it. STEP_LABEL is "the final step" by default and
# "step N" otherwise, which keeps the default output byte-identical.
replace("""    rates = lambda r, o, probe:""",
        """    step_label = "the final step" if a.step is None else "step %d" % a.step
    rates = lambda r, o, probe:""")

replace('L += ["## Primary: G2 valid at the final step, Muon vs AdamW on the log-odds scale", "",',
        'L += ["## Primary: G2 valid at %s, Muon vs AdamW on the log-odds scale" % step_label, "",')

replace('for metric, title in (("final_valid", "G2 valid at the final step, pp (family macro)"),',
        'for metric, title in (("final_valid", "G2 valid at %s, pp (family macro)" % step_label,),')

replace('L += ["", "## G2 first errors at the final step (% of items, worlds pooled)", "",',
        'L += ["", "## G2 first errors at %s (%% of items, worlds pooled)" % step_label, "",')

header = '''"""DERIVED ANALYZER (2026-12-03) -- the v3 coverage 2x2 read at a chosen step.

Derived from vt3_analyze.py by make_vt3_step_analyzer.py for Route A of
AMENDMENT_VT3H_20261203.md. One behaviour changes: --step selects the checkpoint the reading is
taken at, instead of each cell's final step. Everything that makes the number comparable to the
published one is untouched -- the log-odds estimator with the +0.5 correction, both bootstraps and
their seeds, the I_P / I_C / PxC decomposition, and EQUIV = 0.29.

With no --step this file behaves exactly as the original, which is verified by diffing both
outputs on the same campaign.

Say "the estimator is unchanged; the step is a registered choice". Do NOT describe a --step run as
the unmodified analyzer.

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
