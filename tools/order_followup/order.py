"""Line-order statistics of a generated VarTrace solution.

A VarTrace solution writes one line per variable. Each produced line gets two independent labels:

* ``ready``: every operand of the variable was defined by an earlier produced line. A given constant has no
  operands and is always ready. A name that is not a variable of the problem is ``unknown``.
* ``true``: the line is true under the released scorer (tools/analysis/vt_rescore.py): right definition,
  right operand values, right result.

A line that is not ready is a wrong choice of which variable to write next. A ready line that is false is a
wrong reading or a wrong computation inside the right line. A line can be not ready and still true, when
the model skips a line and carries the value in its head; the scorer accepts such solutions.

Two definitions of a solution in order are reported:

* ``dep``: every produced line is ready.
* ``gold``: the first lines define the same variables as the reference solution, in the same order. The
  reference order among given constants follows a hidden slot index, so this definition also counts
  harmless reorderings. It is kept for comparison only.

Pure Python, no third-party imports.
"""
import re

LINE = re.compile(r"([a-z]{3}) = ([^.]*?)\.(?=\s|$)")
ANSWER = re.compile(r"Answer:\s*(-?\d+)")
NAME = re.compile(r"[a-z]{3}")
NUMBER = re.compile(r"-?\d+")


def norm(text):
    return " ".join(text.split())


def premises(prompt):
    """Right-hand side of every premise, keyed by the variable it defines."""
    out = {}
    for line in prompt.split("\n")[1:]:
        if line.startswith("Question:"):
            break
        name, rhs = line.split(" = ", 1)
        out[name] = norm(rhs.rstrip("."))
    return out


def produced(text):
    """Lines of the solution in generation order, before the answer line."""
    m = ANSWER.search(text)
    return LINE.findall(text[:m.start()] if m else text)


def line_true(name, rhs, prem, values):
    """Truth of one produced line for a variable of the problem. Mirrors tools/analysis/vt_rescore.py."""
    parts = [norm(p) for p in rhs.split("=")]
    try:
        last = int(parts[-1])
    except ValueError:
        return False
    if len(parts) >= 2 and not NUMBER.fullmatch(prem[name]):
        if parts[0] != prem[name]:
            return False
        if len(parts) >= 3:
            want = NAME.sub(lambda t: str(values[t.group(0)]), parts[0])
            if norm(parts[1]) != norm(want):
                return False
    return last == values[name]


def walk(row, text):
    """Label every produced line of one output.

    Returns a dict with
      lines        [(name, status, true)] in generation order; status is "ready", "early" or "unknown"
      dep          every produced line is ready
      gold         the first lines follow the reference order
      risk         [(status, true)] of the lines written while every earlier line was true
      first        status of the first false line, or None when every line is true
      first_index  its index among the produced lines
      on_path      for a first false line with status "early": the variable is on the query path
    """
    prem, values = premises(row["prompt"]), row["all_values"]
    gold = [g[0] for g in row["gold_lines"]]
    written, lines = set(), []
    for name, rhs in produced(text):
        if name not in prem:
            lines.append((name, "unknown", False))
            continue
        ready = all(o in written for o in NAME.findall(prem[name]))
        lines.append((name, "ready" if ready else "early", line_true(name, rhs, prem, values)))
        written.add(name)
    first_index = next((i for i, x in enumerate(lines) if not x[2]), None)
    stop = len(lines) if first_index is None else first_index + 1
    first = None if first_index is None else lines[first_index][1]
    return {
        "lines": lines,
        "dep": all(x[1] == "ready" for x in lines),
        "gold": [x[0] for x in lines][:len(gold)] == gold,
        "risk": [(x[1], x[2]) for x in lines[:stop]],
        "first": first,
        "first_index": first_index,
        "on_path": lines[first_index][0] in gold if first == "early" else None,
    }


def valid(row, text):
    """A valid derivation: every produced line is true and the answer is right (omitted lines allowed).

    Agrees with the ``valid`` flag of the released scorer on all 43,520 archived outputs it was checked on.
    """
    m = ANSWER.search(text)
    return m is not None and int(m.group(1)) == row["answer"] and walk(row, text)["first"] is None


FIELDS = ("n", "valid", "dep", "valid_dep", "gold", "valid_gold",
          "risk_ready", "risk_ready_false", "risk_early", "risk_early_false", "risk_unknown",
          "first_ready", "first_early", "first_unknown", "first_early_on_path", "no_false_line_invalid")


def tally(walks, valids):
    """Counts over a group of outputs. ``walks`` are results of ``walk``; ``valids`` are the matching flags."""
    c = dict.fromkeys(FIELDS, 0)
    for w, valid in zip(walks, valids, strict=True):
        valid = bool(valid)
        c["n"] += 1
        c["valid"] += valid
        c["dep"] += w["dep"]
        c["valid_dep"] += valid and w["dep"]
        c["gold"] += w["gold"]
        c["valid_gold"] += valid and w["gold"]
        for status, true in w["risk"]:
            c["risk_" + status] += 1
            if status != "unknown" and not true:
                c[f"risk_{status}_false"] += 1
        if w["first"] is None:
            c["no_false_line_invalid"] += not valid
        else:
            c["first_" + w["first"]] += 1
            c["first_early_on_path"] += bool(w["on_path"])
    return c


def rates(c):
    """Percentages derived from one count dict. A rate with an empty denominator is None."""
    def pct(a, b):
        return 100 * a / b if b else None

    risk = c["risk_ready"] + c["risk_early"] + c["risk_unknown"]
    return {
        "valid": pct(c["valid"], c["n"]),
        "in_order": pct(c["dep"], c["n"]),
        "in_gold_order": pct(c["gold"], c["n"]),
        "valid_in_order": pct(c["valid_dep"], c["dep"]),
        "valid_out_of_order": pct(c["valid"] - c["valid_dep"], c["n"] - c["dep"]),
        # per line written while every earlier line was true
        "line_not_ready": pct(c["risk_early"] + c["risk_unknown"], risk),
        "ready_line_false": pct(c["risk_ready_false"], c["risk_ready"]),
        "early_line_false": pct(c["risk_early_false"], c["risk_early"]),
        # per output
        "first_error_order": pct(c["first_early"] + c["first_unknown"], c["n"]),
        "first_error_content": pct(c["first_ready"], c["n"]),
    }


def split_gap(a, b, key="dep"):
    """Split the difference in valid rate between two arms (b minus a) into three parts, in points.

    ``a`` and ``b`` are count dicts from ``tally``. The parts are the change in the share of outputs in
    order, the change in validity among outputs in order, and the change in validity among the others.
    Each change is weighted by the mean of the two arms, so the three parts add up to the gap exactly.
    """
    def parts(c):
        share = c[key] / c["n"]
        inside = c["valid_" + key] / c[key] if c[key] else 0.0
        rest = c["n"] - c[key]
        outside = (c["valid"] - c["valid_" + key]) / rest if rest else 0.0
        return share, inside, outside

    sa, ia, oa = parts(a)
    sb, ib, ob = parts(b)
    return {
        "gap": 100 * (b["valid"] / b["n"] - a["valid"] / a["n"]),
        "share": 100 * (sb - sa) * ((ia + ib) / 2 - (oa + ob) / 2),
        "inside": 100 * (ib - ia) * (sa + sb) / 2,
        "outside": 100 * (ob - oa) * ((1 - sa) + (1 - sb)) / 2,
    }
