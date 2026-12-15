"""Symbol-slot parsing for official iGSM solution text (RR-surface-v2).

Only symbol slots are read or rewritten: the symbol after ' as ', intermediate
'X = ...' small steps, the 'so X = ...' restatement, and operand tokens of the
' = '-separated expressions. Entity names, numbers, operators and step order are
never edited. Any unrecognised shape raises instead of being skipped.
"""
from __future__ import annotations

import re

CANONICAL = "abcdefghijklmnopqrstuvwxyz"
_DEFINE = re.compile(r"^Define (.+) as (\S)$")
_MIDDLE = re.compile(r"^(\S) = (.+)$")
_LAST = re.compile(r"^so (\S) = (.+)$")
_NUMBER = re.compile(r"^\d+$")
_OPS = (" + ", " - ", " * ")


def _sentences(solution):
    if not solution.endswith("."):
        raise ValueError("solution must end with a period")
    return solution[:-1].split(". ")


def _tokens(part):
    for op in _OPS:
        if op in part:
            pieces = part.split(op)
            if len(pieces) != 2:
                raise ValueError(f"unsupported expression shape: {part!r}")
            return op, pieces
    return None, [part]


def _check_token(token):
    if _NUMBER.match(token):
        return False
    if len(token) != 1 or not token.isalpha():
        raise ValueError(f"operand is neither a number nor a one-letter symbol: {token!r}")
    return True


def parse(solution):
    """Return [(entity, defined_symbol, [(middle_symbol, rhs)], last_rhs)] per sentence."""
    parsed = []
    for sentence in _sentences(solution):
        small = sentence.split("; ")
        if len(small) < 2:
            raise ValueError(f"sentence lacks a 'so' restatement: {sentence!r}")
        head = _DEFINE.match(small[0])
        last = _LAST.match(small[-1])
        if not head or not last or last.group(1) != head.group(2):
            raise ValueError(f"unsupported sentence shape: {sentence!r}")
        middles = []
        for step in small[1:-1]:
            m = _MIDDLE.match(step)
            if not m:
                raise ValueError(f"unsupported intermediate step: {step!r}")
            middles.append((m.group(1), m.group(2)))
        parsed.append((head.group(1), head.group(2), middles, last.group(2)))
    return parsed


def definition_order(solution):
    """Symbols in the order the text introduces them (generation order)."""
    order = []
    for _, symbol, middles, _ in parse(solution):
        order.append(symbol)
        order.extend(s for s, _ in middles)
    return order


def _rewrite_rhs(rhs, mapping):
    parts = []
    for part in rhs.split(" = "):
        op, pieces = _tokens(part)
        out = []
        for token in pieces:
            if _check_token(token):
                if token not in mapping:
                    raise ValueError(f"symbol referenced before its definition: {token!r}")
                token = mapping[token]
            out.append(token)
        parts.append(op.join(out) if op else out[0])
    return " = ".join(parts)


def rename(solution, mapping):
    """Apply a symbol bijection to symbol slots only."""
    sentences = []
    for entity, symbol, middles, last_rhs in parse(solution):
        steps = [f"Define {entity} as {mapping[symbol]}"]
        steps += [f"{mapping[s]} = {_rewrite_rhs(rhs, mapping)}" for s, rhs in middles]
        steps.append(f"so {mapping[symbol]} = {_rewrite_rhs(last_rhs, mapping)}")
        sentences.append("; ".join(steps))
    return ". ".join(sentences) + "."


def canonicalize(solution):
    """Rename symbols to a, b, c, ... in definition order; return (text, mapping).

    Fails closed: gold symbols must be unique, the rewrite must be exactly
    reversible, and numbers, operators and entity names must be unchanged.
    """
    order = definition_order(solution)
    if len(set(order)) != len(order):
        raise ValueError("gold solution reuses a symbol; refusing to canonicalize")
    if len(order) > len(CANONICAL):
        raise ValueError("more symbols than canonical letters")
    mapping = dict(zip(order, CANONICAL))
    text = rename(solution, mapping)
    inverse = {v: k for k, v in mapping.items()}
    if rename(text, inverse) != solution:
        raise ValueError("canonical renaming is not exactly reversible")
    if definition_order(text) != list(CANONICAL[:len(order)]):
        raise ValueError("canonical text does not define a, b, c, ... in order")
    if re.findall(r"\d+|[+*\-]", text) != re.findall(r"\d+|[+*\-]", solution):
        raise ValueError("canonical renaming changed a number or operator")
    if [p[0] for p in parse(text)] != [p[0] for p in parse(solution)]:
        raise ValueError("canonical renaming changed an entity name")
    return text, mapping


def is_canonical(solution):
    order = definition_order(solution)
    return order == list(CANONICAL[:len(order)])
