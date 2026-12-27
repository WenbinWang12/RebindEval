"""iGSM dependency diagnostic on the original op=5 solution format.

An entity is a full quantity name. Temporary letters are scoped aliases and
intermediate equations inside a Define step do not count as extra entities.
The reference derivation defines the dependency graph, not a unique order.
The diagnostic does not replace the archived official solution checker.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re

_DEF = re.compile(r"Define (.+?) as ([A-Za-z]);\s*(.+)")
_OP = re.compile(r"(\d+|[A-Za-z])\s*([+*-])\s*(\d+|[A-Za-z])")
_SYM = re.compile(r"[A-Za-z]")
_PREMISE = re.compile(r"(?:^|\. )The number of each (.+?) equals ")


@lru_cache(maxsize=16384)
def _steps(text):
    body = " ".join(text.split("Answer:", 1)[0].split()).rstrip(".")
    result = []
    for sentence in re.split(r"\.\s+", body) if body else ():
        m = _DEF.fullmatch(sentence)
        result.append(m.groups() if m else None)
    return tuple(result)


def _decode(step, bindings):
    """Resolve an entity's arithmetic into symbols of quantities and numbers.

    A binary operation requires its numeric substitution as well as its
    modulo-23 result. Commuting a sum/product together with its operands is OK.
    """
    _, symbol, body = step
    if symbol in bindings:
        raise ValueError("reused symbol")
    local, deps = {}, set()

    def operand(token):
        if token.isdigit():
            return ("constant", int(token)), int(token)
        if token in local:
            return local[token]
        if token not in bindings:
            raise ValueError("unbound operand")
        name, value = bindings[token]
        deps.add(name)
        return ("entity", name), value

    parts = body.split(";")
    if len(parts) > 2:
        raise ValueError("unexpected number of intermediate assignments")
    for i, part in enumerate(parts):
        lhs, *rhs = (x.strip() for x in part.strip().removeprefix("so ").split("="))
        if not _SYM.fullmatch(lhs) or lhs in bindings or lhs in local:
            raise ValueError("invalid or reused symbol")
        if (i == len(parts) - 1) != (lhs == symbol):
            raise ValueError("assignment order")
        if len(rhs) == 1 and rhs[0].isdigit():
            value = int(rhs[0])
            expression = ("constant", value)
        elif len(rhs) == 3 and rhs[2].isdigit():
            op, numbers = _OP.fullmatch(rhs[0]), _OP.fullmatch(rhs[1])
            if not op or not numbers:
                raise ValueError("unsupported expression")
            l, sign, r = op.groups()
            left, x = operand(l)
            right, y = operand(r)
            value = int(rhs[2])
            if numbers.groups() != (str(x), sign, str(y)) or value != {
                    "+": x + y, "-": x - y, "*": x * y}[sign] % 23:
                raise ValueError("numeric substitution or result")
            if sign in ("+", "*") and left > right:
                left, right = right, left
            expression = (sign, left, right)
            if i and next(iter(local)) not in (l, r):
                raise ValueError("unused temporary")
        else:
            raise ValueError("malformed equation")
        local[lhs] = expression, value
    return frozenset(deps), expression, value, frozenset(local)


@dataclass(frozen=True)
class Graph:
    nodes: dict


def graph(target):
    """Build the reference quantity DAG from the actual surface, including aliases."""
    bindings, used, nodes = {}, set(), {}
    for step in _steps(target):
        if step is None or step[0] in nodes:
            raise ValueError("unrecognized or duplicate reference definition")
        name, symbol, _ = step
        deps, expr, value, aliases = _decode(step, bindings)
        if used & aliases:
            raise ValueError("reused reference symbol")
        used.update(aliases)
        bindings[symbol] = (name, value)
        nodes[name] = (deps, expr, value)
    if not nodes:
        raise ValueError("empty reference")
    return Graph(nodes)


def explicit_premises(problem):
    names = _PREMISE.findall(problem)
    if len(names) != problem.count(" equals ") or not names:
        raise ValueError("unexpected premise syntax")
    return frozenset(names)


def classify(reference, text, premises=()):
    """Return complete topological coverage, gold entity order, first discrepancy.

    Content tests only run on a legal entity choice after an intact prefix.
    The complete-order flags depend on chosen entities alone.
    """
    nodes = reference.nodes
    written, bindings, used = set(), {}, set()
    names, first, ordered = [], None, True
    for step in _steps(text):
        name = step[0] if step else None
        names.append(name)
        status = None
        if step is None:
            status = "unparsed"
        elif name not in nodes:
            status = "outside_premise" if name in premises else "outside_other"
        elif name in written:
            status = "repeat"
        elif not nodes[name][0].issubset(written):
            status = "early"
        if status:
            ordered = False
            first = first or status
        elif first is None:
            try:
                deps, expr, value, aliases = _decode(step, bindings)
            except ValueError:
                first = "content"
            else:
                if used & aliases or nodes[name] != (deps, expr, value):
                    first = "content"
                else:
                    used.update(aliases)
                    bindings[step[1]] = (name, value)
        written.add(name)
    complete = ordered and len(written) == len(nodes)
    if first is None and not complete:
        first = "incomplete"
    return complete, tuple(names) == tuple(nodes), first
