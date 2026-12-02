"""VarTrace: in-context variable tracing with renamable variables (task definition, exact solver and checker).

A problem lists assignments over named variables in some premise order (constants, copies, +constant, sums and
differences mod 23) and asks for one variable. The gold solution evaluates exactly the query's dependency closure in
topological order (ties by slot index), one line per variable:
    "dob = kiv + 4 = 7 + 4 = 11."
and ends with "Answer: <v>". A family is a dependency template over slots; a parent fixes the constants; a surface is
(name map: slot -> name, premise order). Everything here is pure Python and deterministic.
"""
from __future__ import annotations

import hashlib
import json
import random
import re

MOD = 23
CONS = "bdfgklmnprstvz"
VOWELS = "aeiou"


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def rng_for(*key) -> random.Random:
    return random.Random(int(digest(["vartrace-v1", *key])[:16], 16))


def name_pool(n=96):
    words = [a + b + c for a in CONS for b in VOWELS for c in CONS]
    rng_for("names").shuffle(words)
    return sorted(words[:n])


# ---------------------------------------------------------------- templates
# A template is a list of slots; slot i has op in {"const", "copy", "addc", "add", "sub"} and argument slots < i.
# The query is the last slot. Distractor slots are not in the query's dependency closure.

def make_template(family: int):
    """16 families: query depth 2..5 (4 levels) x 4 shapes (chain, tree, chain+distractors, tree+distractors)."""
    depth = 2 + family // 4
    shape = family % 4
    rng = rng_for("template", family)
    slots = []

    def add(op, args):
        slots.append({"op": op, "args": list(args)})
        return len(slots) - 1

    inputs = [add("const", []) for _ in range(2 if shape in (0, 2) else 3)]
    frontier = inputs[0]
    for level in range(depth):
        if shape in (0, 2):        # chain: each step uses the previous value and possibly one input
            op = rng.choice(["addc", "add", "sub", "copy"] if level else ["addc", "add", "sub"])
            args = [frontier] if op in ("addc", "copy") else [frontier, rng.choice([s for s in inputs if s != frontier])]
        else:                      # tree: combine two earlier computed or input slots
            pool = [s for s in range(len(slots)) if s != frontier]
            op = rng.choice(["add", "sub"])
            args = [frontier, rng.choice(pool)]
        frontier = add(op, args)
    query = frontier
    if shape in (2, 3):            # distractors: three extra assignments outside the query's dependency closure
        for _ in range(3):
            src = rng.randrange(len(slots))
            op = rng.choice(["addc", "add", "copy"])
            add(op, [src] if op in ("addc", "copy") else [src, rng.choice(inputs)])
    return {"family": family, "depth": depth, "shape": shape, "slots": slots, "query": query}


def closure(template):
    need, stack = set(), [template["query"]]
    while stack:
        s = stack.pop()
        if s in need:
            continue
        need.add(s)
        stack.extend(template["slots"][s]["args"])
    return sorted(need)


def instantiate(template, rng):
    """Constants of a parent: input values and +c constants, uniform mod 23."""
    consts = {}
    for i, slot in enumerate(template["slots"]):
        if slot["op"] in ("const", "addc"):
            consts[i] = rng.randrange(MOD) if slot["op"] == "const" else rng.randrange(1, MOD)
    return consts


def evaluate(template, consts):
    vals = []
    for i, slot in enumerate(template["slots"]):
        a = [vals[j] for j in slot["args"]]
        op = slot["op"]
        vals.append(consts[i] if op == "const" else a[0] if op == "copy" else (a[0] + consts[i]) % MOD
                    if op == "addc" else (a[0] + a[1]) % MOD if op == "add" else (a[0] - a[1]) % MOD)
    return vals


def premise(template, consts, names, i):
    slot, n = template["slots"][i], names
    op, a = slot["op"], slot["args"]
    rhs = (str(consts[i]) if op == "const" else n[a[0]] if op == "copy" else f"{n[a[0]]} + {consts[i]}"
           if op == "addc" else f"{n[a[0]]} + {n[a[1]]}" if op == "add" else f"{n[a[0]]} - {n[a[1]]}")
    return f"{n[i]} = {rhs}."


def solution_lines(template, consts, names):
    vals = evaluate(template, consts)
    out = []
    for i in closure(template):
        slot, op, a = template["slots"][i], template["slots"][i]["op"], template["slots"][i]["args"]
        n = names
        if op == "const":
            out.append((i, f"{n[i]} = {vals[i]}."))
        elif op == "copy":
            out.append((i, f"{n[i]} = {n[a[0]]} = {vals[i]}."))
        elif op == "addc":
            out.append((i, f"{n[i]} = {n[a[0]]} + {consts[i]} = {vals[a[0]]} + {consts[i]} = {vals[i]}."))
        else:
            sym = "+" if op == "add" else "-"
            out.append((i, f"{n[i]} = {n[a[0]]} {sym} {n[a[1]]} = {vals[a[0]]} {sym} {vals[a[1]]} = {vals[i]}."))
    return out, vals


def render(template, consts, names, order):
    """order: permutation of slot indices for the premise listing."""
    lines = [premise(template, consts, names, i) for i in order]
    q = names[template["query"]]
    prompt = ("Variables (arithmetic modulo 23):\n" + "\n".join(lines)
              + f"\nQuestion: What is the value of {q}?\nSolution:")
    sol, vals = solution_lines(template, consts, names)
    target = " " + " ".join(s for _, s in sol) + f"\nAnswer: {vals[template['query']]}"
    return prompt, target, vals[template["query"]]


LINE = re.compile(r"([a-z]{3}) = ([^.]*?)\.(?=\s|$)")
ANSWER = re.compile(r"Answer:\s*(-?\d+)")


def check(row, generated: str):
    """Exact checking. Returns answer/solution correctness and the first-error class:
    ok | missing_step | binding (a step's value equals the gold value of a different variable of the problem) |
    memorized (CF only: a step's value equals that variable's value in the trained parent) | arithmetic | format."""
    gold_lines = row["gold_lines"]               # [[name, full line text, value], ...] in solution order
    m = ANSWER.search(generated)
    answer = int(m.group(1)) if m else None
    sol_text = generated[:m.start()] if m else generated
    produced = {}
    for name, rhs in LINE.findall(sol_text):
        produced.setdefault(name, f"{name} = {rhs}.")
    gold_text = " ".join(line for _, line, _ in gold_lines)
    solution_ok = " ".join(sol_text.split()) == " ".join(gold_text.split()) and answer == row["answer"]
    first = "ok" if solution_ok else None
    if first is None:
        values = {n: v for n, v in row["all_values"].items()}
        for name, line, value in gold_lines:
            got = produced.get(name)
            if got is None:
                first = "missing_step"
                break
            if " ".join(got.split()) == " ".join(line.split()):
                continue
            tail = got.rstrip(".").split("=")[-1].strip()
            try:
                got_v = int(tail)
            except ValueError:
                first = "format"
                break
            if got_v == value:
                continue
            trained = row.get("trained_values", {})
            if name in trained and got_v == trained[name] and got_v != value:
                first = "memorized"
            elif any(v == got_v for n, v in values.items() if n != name):
                first = "binding"
            else:
                first = "arithmetic"
            break
        if first is None:
            first = "answer_line" if answer != row["answer"] else "format"
    out = {"answer_correct": answer == row["answer"], "solution_correct": solution_ok, "first_error": first,
           "predicted_answer": answer}
    if "trained_answer" in row:
        out["memorized_answer"] = answer is not None and answer == row["trained_answer"] != row["answer"]
    return out
