"""Form of the first false line of a generated solution, as family measures for the follow-up reports.

Added on 2026-12-30. See FOLLOWUP_20261230.md, part E. The classes were defined on the generations
of the 300M and 130M optimizer switch and of the public models. No generation of the data switch,
the spectral grid, the 520M and 1.2B switch or the direction-by-length runs had been read.

Every Rebind output of a transfer panel falls in exactly one class. A class depends only on the
prompt and the generated text, never on the reference order of the lines. NumPy only.
"""
import re
from collections import defaultdict

import numpy as np

from . import order

NUMBER, NAME, norm = order.NUMBER, order.NAME, order.norm
MODULUS = re.compile(r"arithmetic modulo (\d+)")

# One class per output, tested in this order.
FORMS = (
    "valid",            # every line is true and the answer is right
    "no_false_line",    # every line is true, the answer is wrong or missing
    "outside",          # the first false line has a name that is not a variable of the problem
    "given_line",       # ... the name of a given, with anything but its number
    "as_given",         # ... a computed variable written like a given: "name = number."
    "other_line",       # ... a computed variable with a right-hand side that is not its definition
    "garbled",          # ... its definition, without one number per operand or without a result
    "given_misread",    # ... its definition, and the first wrong operand number belongs to a given
    "written_misread",  # ... to a computed variable that an earlier line wrote
    "premature",        # ... to a computed variable that no earlier line wrote
    "arithmetic",       # ... its definition with every operand number right and the result wrong
)
SUMS = {
    "own_definition": ("garbled", "given_misread", "written_misread", "premature", "arithmetic"),
    "operand_number": ("given_misread", "written_misread", "premature"),
    "false_line": FORMS[2:],
}
KEYS = FORMS + tuple(SUMS)
# The registered secondary measure of the mixed-design experiments, and the classes shown next to it.
PRIMARY = "as_given"
SHOWN = ("as_given", "premature", "given_misread", "own_definition", "false_line")


def values(prem, modulus):
    """Value of every variable of a problem, from the right-hand sides of its premises."""
    out = {}

    def get(name, depth):
        if name not in out:
            tokens = prem[name].split()
            if depth > len(prem) or len(tokens) not in (1, 3) or (len(tokens) == 3 and tokens[1] not in ("+", "-")):
                raise ValueError("Unreadable premise of " + name)
            x = [int(t) if NUMBER.fullmatch(t) else get(t, depth + 1) for t in tokens[::2]]
            out[name] = (x[0] if len(x) == 1 else x[0] + x[1] if tokens[1] == "+" else x[0] - x[1]) % modulus
        return out[name]
    for name in prem:
        get(name, 0)
    return out


def classify(row):
    """Class of one generated solution. ``row`` is a prediction of ch_transfer.evaluate."""
    prompt, text = row["prompt"], row["generated_text"]
    prem = order.premises(prompt)
    vals = values(prem, int(MODULUS.search(prompt).group(1)))
    ref = dict(prompt=prompt, all_values=vals, gold_lines=order.produced(row["target"]), answer=row["gold_answer"])
    if not order.valid(ref, row["target"]):
        raise ValueError("The reference solution does not follow from the premises " + row["id"])
    walk = order.walk(ref, text)
    j = walk["first_index"]
    if (walk["first"], j, order.valid(ref, text)) != (row["first"], row["first_index"], row["valid"]):
        raise ValueError("The stored labels do not follow from the text " + row["id"])
    if j is None:
        return "valid" if row["valid"] else "no_false_line"
    lines = order.produced(text)
    name, rhs = lines[j]
    if name not in prem:
        return "outside"
    if NUMBER.fullmatch(prem[name]):
        return "given_line"
    parts = [norm(p) for p in rhs.split("=")]
    if len(parts) == 1 and NUMBER.fullmatch(parts[0]):
        return "as_given"
    if len(parts) < 2 or parts[0] != prem[name]:
        return "other_line"
    want = parts[0].split()
    # A copy "x = y." is written "x = y = 5.": its operand number is also its result.
    got = parts[1].split() if len(parts) >= 3 else parts[1:] if len(want) == 1 else []
    if (not NUMBER.fullmatch(parts[-1]) or len(got) != len(want)
            or any(not NUMBER.fullmatch(b) if NAME.fullmatch(a) else a != b for a, b in zip(want, got))):
        return "garbled"
    written = {n for n, _ in lines[:j]}
    for a, b in zip(want, got):
        if NAME.fullmatch(a) and int(b) != vals[a]:
            return ("given_misread" if NUMBER.fullmatch(prem[a]) else
                    "written_misread" if a in written else "premature")
    return "arithmetic"


def table(packet):
    """Percent of the 16 Rebind outputs of every family in each class: a 16 x len(KEYS) array, families sorted."""
    by = defaultdict(list)
    for r in packet["transfer"]["predictions"]:
        if r["arm"] == "rebind":
            by[r["family_id"]].append(classify(r))
    if len(by) != 16 or any(len(v) != 16 for v in by.values()):
        raise ValueError("Expected 16 Rebind outputs in each of 16 families")
    out = np.array([[sum(c == k for c in by[f]) for k in FORMS] for f in sorted(by)], dtype=np.float64) * (100 / 16)
    out = np.column_stack([out, *[out[:, [FORMS.index(k) for k in parts]].sum(1) for parts in SUMS.values()]])
    if (not np.allclose(out[:, :len(FORMS)].sum(1), 100)
            or not np.isclose(out[:, 0].mean(), 100 * packet["transfer"]["macro"]["rebind"]["valid"])):
        raise ValueError("Classes do not partition the outputs or disagree with the stored valid rate")
    return out
