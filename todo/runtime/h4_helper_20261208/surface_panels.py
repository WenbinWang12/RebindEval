"""Freeze task-preserving dev panels using official iGSM parameter objects.

No model inference/training. No unrestricted substring replacement: each
replacement is a complete official parameter name, maps the same parameter
index under a layer-preserving entity-name bijection, and is reversible.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from datetime import datetime, timezone

COMMIT = "a1ed1d04600add811beb08b58d9912ed30999642"
VERSION = "surface-dev-v1"
CONDITIONS = ("dev_original", "dev_entity_permutation", "dev_premise_permutation")
SALT = "rr-surface-dev-20261020-v1"


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(4 << 20), b""):
            h.update(part)
    return h.hexdigest()


def jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def stable_seed(parent_id, purpose):
    return int(hashlib.sha256(f"{SALT}|{parent_id}|{purpose}".encode()).hexdigest()[:16], 16)


def complete_replace(text, mapping):
    """Simultaneous lexical substitution of complete official parameter names."""
    if not mapping:
        return text
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("parameter name replacement must be injective")
    keys = sorted(mapping, key=lambda x: (-len(x), x))
    # Names can contain apostrophes. Outer boundaries forbid matching inside
    # another token; overlapping keys use longest-first matching.
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(k) for k in keys) + r")(?!\w)")
    return pattern.sub(lambda m: mapping[m.group()], text)


def permutation_spec(problem, parent_id, seen_names):
    rng = random.Random(stable_seed(parent_id, "entity-permutation"))
    layers = []
    unique = set(map(tuple, problem.unique))
    for i, names in enumerate(problem.N):
        dest = list(range(len(names)))
        for flag in (False, True):
            indices = [j for j in range(len(names))
                       if ((i, j) in unique) == flag and names[j] in seen_names]
            if len(indices) > 1:
                shuffled = indices[:]
                rng.shuffle(shuffled)
                # Rotation of a seeded ordering gives no fixed points.
                replacement = shuffled[1:] + shuffled[:1]
                for j, k in zip(shuffled, replacement):
                    dest[j] = k
        layers.append(dest)
    if all(p == list(range(len(p))) for p in layers):
        raise ValueError("no legal entity permutation exists")
    return {"kind": "within_layer_seen_name_permutation", "layer_permutations": layers}


def premise_spec(problem, parent_id):
    n = len(problem.problem) - 1
    perm = list(range(n))
    random.Random(stable_seed(parent_id, "premise-permutation")).shuffle(perm)
    if perm == list(range(n)):
        perm = perm[1:] + perm[:1]
    return {"kind": "premise_permutation", "premise_permutation": perm}


def render_question(problem):
    l, i, j, k = problem.ques_idx
    if l == 0:
        return f"How many {problem.N[i+1][k]} does {problem.N[i][j]} have?"
    if l == 1:
        return f"How many {problem.ln[k]} does {problem.N[i][j]} have?"
    raise ValueError("unsupported official question parameter")


def apply_transform(problem, spec):
    q = copy.deepcopy(problem)
    kind = spec["kind"]
    if kind == "identity":
        return q
    if kind == "premise_permutation":
        perm = spec["premise_permutation"]
        n = len(problem.problem) - 1
        if any(type(i) is not int for i in perm) or sorted(perm) != list(range(n)):
            raise ValueError("premise permutation must be an exact bijection")
        if perm == list(range(n)):
            raise ValueError("premise intervention must change presentation order")
        q.problem = [problem.problem[i] for i in perm] + [problem.problem[-1]]
        zero_positions = [i for i, p in enumerate(problem.problem_order) if p[0] == 0]
        old_params = [problem.problem_order[i] for i in zero_positions]
        if len(old_params) != n:
            raise ValueError("official premise-to-parameter correspondence mismatch")
        for place, old_index in zip(zero_positions, perm):
            q.problem_order[place] = old_params[old_index]
        return q
    if kind != "within_layer_seen_name_permutation":
        raise ValueError(f"unknown transform {kind!r}")
    permutations = spec["layer_permutations"]
    if len(permutations) != len(problem.N):
        raise ValueError("wrong number of entity layers")
    unique = set(map(tuple, problem.unique))
    for i, (names, perm) in enumerate(zip(problem.N, permutations)):
        if any(type(j) is not int for j in perm) or sorted(perm) != list(range(len(names))):
            raise ValueError("entity names require a layer-wise exact bijection")
        if any(((i, j) in unique) != ((i, k) in unique) for j, k in enumerate(perm)):
            raise ValueError("entity name permutation changed each/unique semantics")
        q.N[i] = [names[j] for j in perm]
    if q.N == problem.N:
        raise ValueError("entity intervention must change names")
    old_names = [problem.get_ntn(p) for p in problem.all_param]
    new_names = [q.get_ntn(p) for p in q.all_param]
    if len(set(old_names)) != len(old_names) or len(set(new_names)) != len(new_names):
        raise ValueError("ambiguous official parameter names")
    name_map = dict(zip(old_names, new_names))
    param_map = {problem.get_param(p): q.get_param(p) for p in problem.all_param}
    inverse_params = {v:k for k,v in param_map.items()}
    inverse_names = {v:k for k,v in name_map.items()}
    for p, text in problem.prob_dict.items():
        q.prob_dict[p] = complete_replace(text, param_map)
        if complete_replace(q.prob_dict[p], inverse_params) != text:
            raise ValueError("premise parameter substitution not exactly reversible")
    q.problem = [q.prob_dict[p] for p in q.problem_order if p[0] == 0] + [render_question(q)]
    q.solution = [complete_replace(text, name_map) for text in problem.solution]
    if [complete_replace(text, inverse_names) for text in q.solution] != problem.solution:
        raise ValueError("solution parameter substitution not exactly reversible")
    q.name2param_dict = {q.get_ntn(p): p for p in q.all_param}
    if any(q.name2param(q.get_ntn(p)) != p for p in q.all_param):
        raise ValueError("transformed official parameter lookup mismatch")
    return q


def invariant_signature(problem):
    """Excludes surface names/order; includes all numerical and dependency facts."""
    return canonical_sha({
        "template_nodes": sorted(map(list, problem.template.nodes)),
        "template_edges": sorted([list(a), list(b)] for a, b in problem.template.edges),
        "whole_template_edges": sorted([list(a), list(b)] for a, b in problem.whole_template.edges),
        "question": list(problem.ques_idx),
        "topological_order": list(map(list, problem.topological_order)),
        "lookup": sorted([repr(p), int(v.a)] for p, v in problem.lookup.items()),
        "answer": int(problem.ans),
        "unique_flags": sorted(map(list, problem.unique)),
    })


class SurfaceProblemBuilder:
    """Reconstruct validated Problem objects for scoring generated surface rows."""
    def __init__(self, root):
        self.root = Path(root)
        self.igsm = self.root / "iGSM_legacy_a1ed1d0"
        os.environ.update(HF_HOME=str(self.root/"cache/huggingface"),
                          HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        sys.path[:0] = [str(self.root/"Muon_Rare_Composition_Pilot_v1"), str(self.igsm)]
        actual = subprocess.check_output(["git", "-C", str(self.igsm), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(self.igsm), "status", "--porcelain",
                                         "--untracked-files=no"], text=True).strip()
        if actual != COMMIT or dirty:
            raise ValueError("official source commit/cleanliness mismatch")
        from rrpilot.fixed_dag import instantiate, load_prototype
        from data_gen.pretrain.id_gen import IdGen
        from tools.tools_test import true_correct
        self.instantiate, self.load_prototype = instantiate, load_prototype
        self.IdGen, self.true_correct = IdGen, true_correct
        self.prototypes = {}
        self.raw = {r["id"]:r for r in jsonl(self.root/"data/rr_formal_v5/dev.jsonl")}
        self.runner = {r["id"]:r for r in jsonl(self.root/"data/rr_formal_v5/runner_v1/dev.jsonl")}
        self.train_text = collections.defaultdict(list)
        for r in jsonl(self.root/"data/rr_formal_v5/train.jsonl"):
            self.train_text[r["family_id"]].append(r["problem"])
        needed = {r["prototype_id"] for r in self.raw.values()}
        self.native = {r["id"]:r for r in jsonl(self.root/"data/native80k/pool.jsonl") if r["id"] in needed}

    def base(self, source):
        if source["id"] not in self.raw or source != self.raw[source["id"]]:
            raise ValueError("source record differs from frozen original dev bank")
        key = source["prototype_id"]
        if key not in self.prototypes:
            self.prototypes[key] = self.load_prototype(self.igsm, self.native[key])[0]
        p, gen = self.instantiate(self.igsm, self.prototypes[key], source["generator_kwargs"],
                                  int(source["value_seed"]))
        if gen.prob.strip() != source["problem"] or gen.sol.strip() != source["solution"]:
            raise ValueError("official source reconstruction mismatch")
        if canonical_sha(gen.prob.strip()) != source["problem_sha256"]:
            raise ValueError("source problem hash mismatch")
        return p

    def render(self, problem, source):
        gen = self.IdGen(**source["generator_kwargs"])
        gen.gen_prob(list(range(23)), p_format="pq", problem=problem)
        return gen.prob.strip(), gen.sol.strip()

    def seen_names(self, problem, family):
        text = "\n".join(self.train_text[family])
        return {name for layer in problem.N for name in layer
                if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text)}

    def build(self, row):
        """Return transformed Problem; reject any mismatch between object and row."""
        source = row["surface_source_record"]
        p = self.base(source)
        q = apply_transform(p, row["transformation"])
        if invariant_signature(q) != invariant_signature(p):
            raise ValueError("mathematical problem changed")
        problem_text, solution = self.render(q, source)
        source_runner = self.runner[source["id"]]
        expected_prompt = prompt_for(source_runner, source["problem"], problem_text)
        expected_target = f" {solution}\nAnswer: {source['answer']}"
        if row["prompt"] != expected_prompt or row["target"] != expected_target:
            raise ValueError("stored prompt/target differ from transformed official object")
        if row["answer"] != source["answer"] or int(q.ans) != source["answer"]:
            raise ValueError("answer changed")
        if row["problem"] != problem_text or row["solution"] != solution:
            raise ValueError("stored raw problem/solution mismatch")
        if row["math_instance_key"] != source["math_instance_key"]:
            raise ValueError("numeric graph key changed")
        known = self.seen_names(p, source["family_id"])
        for layer in q.N:
            for name in layer:
                if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", problem_text) and name not in known:
                    raise ValueError("transformed prompt introduces a name absent from training")
        from rrpilot.program import parse_gold, same_family
        actual_program = parse_gold(list(q.solution), int(q.ans))
        if actual_program["numeric_graph_hash"] != source["program"]["numeric_graph_hash"]:
            raise ValueError("rendered program numeric graph changed")
        if not same_family(actual_program, source["program"]):
            raise ValueError("rendered program dependency structure changed")
        ok, _, _ = self.true_correct(" " + solution, q)
        if not ok:
            raise ValueError("transformed official gold rejected")
        return q


def prompt_for(runner, old_problem, new_problem):
    prefix, sep, suffix = runner["prompt"].partition("\n\nProblem:\n")
    if not sep or suffix != old_problem + "\n\nSolution:":
        raise ValueError("source prompt boundary/contents mismatch")
    return prefix + sep + new_problem + "\n\nSolution:"


def make_row(builder, source, condition):
    p = builder.base(source)
    spec = ({"kind": "identity"} if condition == CONDITIONS[0] else
            permutation_spec(p, source["id"], builder.seen_names(p, source["family_id"]))
            if condition == CONDITIONS[1] else
            premise_spec(p, source["id"]))
    q = apply_transform(p, spec)
    text, solution = builder.render(q, source)
    original = builder.runner[source["id"]]
    row = copy.deepcopy(original)
    row.update({
        "id": source["id"] if condition == CONDITIONS[0] else source["id"] + "::" + condition,
        "parent_id": source["id"], "condition": condition,
        "prompt": prompt_for(original, source["problem"], text),
        "target": f" {solution}\nAnswer: {source['answer']}",
        "problem": text, "solution": solution,
        "surface_source_record": source, "transformation": spec,
        "source_commit": COMMIT, "problem_sha256": canonical_sha(text),
        "provenance": {
            "version": VERSION, "source_parent_id": source["id"],
            "source_problem_sha256": source["problem_sha256"],
            "mathematical_invariant_sha256": invariant_signature(p),
            "selection": "family_id sorted, id sorted, first 8 per family",
            "test_outputs_not_used": True, "no_training": True,
            "name_vocabulary": "same parent problem, layer- and unique-status-preserving permutation",
            "prompt_contains_gold_solution": False,
        },
    })
    builder.build(row)
    if condition == CONDITIONS[0] and (row["prompt"] != original["prompt"] or row["target"] != original["target"]):
        raise ValueError("original control changed")
    if condition != CONDITIONS[0] and row["prompt"] == original["prompt"]:
        raise ValueError("intervention did not change prompt")
    if condition == CONDITIONS[2] and row["target"] != original["target"]:
        raise ValueError("premise permutation changed solution target")
    return row


def negative_checks(builder, originals, renamed, shuffled):
    checks = {}
    def rejected(name, row):
        try:
            builder.build(row)
        except (ValueError, AssertionError, KeyError):
            checks[name] = True
        else:
            raise ValueError(f"negative mutation accepted: {name}")
    bad = copy.deepcopy(renamed[0]); bad["transformation"]["layer_permutations"][0][1] = bad["transformation"]["layer_permutations"][0][0]
    rejected("non_bijective_entity_map", bad)
    bad = copy.deepcopy(renamed[0]); bad["transformation"]["layer_permutations"][0][0] = len(bad["transformation"]["layer_permutations"][0])
    rejected("entity_index_outside_layer", bad)
    bad = copy.deepcopy(shuffled[0]); bad["transformation"]["premise_permutation"][1] = bad["transformation"]["premise_permutation"][0]
    rejected("duplicated_premise", bad)
    bad = copy.deepcopy(shuffled[0]); bad["prompt"] = bad["prompt"].replace("\n\nSolution:", "\nAnswer: 0\n\nSolution:")
    rejected("injected_answer_in_prompt", bad)
    bad = copy.deepcopy(originals[0]); bad["answer"] = (bad["answer"] + 1) % 23
    rejected("changed_answer", bad)
    bad = copy.deepcopy(originals[0]); bad["prompt"] = bad["prompt"].replace("modulo 23", "modulo 22")
    rejected("changed_numeric_prompt", bad)
    bad = copy.deepcopy(renamed[0]); bad["target"] = originals[0]["target"]
    rejected("unsynchronized_solution_names", bad)
    bad = copy.deepcopy(originals[0]); bad["surface_source_record"]["problem"] += " extra."
    rejected("changed_source_problem", bad)
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    args.out.mkdir(parents=True, exist_ok=False)
    builder = SurfaceProblemBuilder(args.root)
    selected = []
    for family in sorted({r["family_id"] for r in builder.raw.values()}):
        selected.extend(sorted((r for r in builder.raw.values() if r["family_id"] == family),
                               key=lambda r:r["id"])[:8])
    if len(selected) != 128 or len({r["family_id"] for r in selected}) != 16:
        raise ValueError("expected 16 x 8 development parents")
    panels = {}
    for condition in CONDITIONS:
        output = []
        for source in selected:
            with contextlib.redirect_stdout(io.StringIO()):
                output.append(make_row(builder, source, condition))
        panels[condition] = output
        print(json.dumps({"condition":condition, "rows":len(output), "gold_verified":True}), flush=True)
    with contextlib.redirect_stdout(io.StringIO()):
        checks = negative_checks(builder, *[panels[c] for c in CONDITIONS])
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.root/"models/adamw_130m_4", local_files_only=True)
    length_rows = []
    for condition, output in panels.items():
        for row in output:
            p = len(tok.encode(row["prompt"], add_special_tokens=False))
            t = len(tok.encode(row["target"], add_special_tokens=False)) + 1
            if p > 1024 or t > 768 or p + t > 2048:
                raise ValueError("surface row exceeds frozen context bounds")
            length_rows.append({"id":row["id"], "parent_id":row["parent_id"], "condition":condition,
                                "prompt_tokens":p, "target_tokens_including_eos":t})
    filenames = dict(zip(CONDITIONS, ("dev_original128.jsonl", "dev_entity_permutation128.jsonl",
                                     "dev_premise_permutation128.jsonl")))
    for condition, path in filenames.items():
        save_jsonl(args.out/path, panels[condition])
    save_jsonl(args.out/"surface_token_lengths.jsonl", length_rows)
    save_json(args.out/"surface_parent_ids.json", {
        "selection": "family_id sorted; within family id sorted; first 8",
        "parent_ids": [r["id"] for r in selected],
        "per_family": dict(collections.Counter(r["family_id"] for r in selected)),
    })
    save_json(args.out/"surface_negative_tests.json", {"status":"pass", "checks":checks})
    sources = [Path(__file__), args.root/"data/rr_formal_v5/dev.jsonl",
               args.root/"data/rr_formal_v5/runner_v1/dev.jsonl",
               args.root/"data/rr_formal_v5/train.jsonl",
               args.root/"Muon_Rare_Composition_Pilot_v1/rrpilot/fixed_dag.py",
               args.root/"Muon_Rare_Composition_Pilot_v1/rrpilot/program.py",
               args.root/"iGSM_legacy_a1ed1d0/math_gen/problem_gen.py",
               args.root/"iGSM_legacy_a1ed1d0/tools/tools_test.py"]
    source_hashes = {str(p):file_sha(p) for p in sources}
    manifest = {
        "status":"pass", "version":VERSION, "created_utc":datetime.now(timezone.utc).isoformat(),
        "official_commit":COMMIT, "official_tracked_files_clean":True,
        "parents":128, "conditions":list(CONDITIONS), "rows":384,
        "all_gold_official_verified":True, "all_numeric_graphs_preserved":True,
        "all_parameter_dependencies_preserved":True, "all_question_parameters_preserved":True,
        "original_control_prompt_target_identical":True, "all_intervention_prompts_changed":True,
        "premise_control_target_identical":True, "all_name_substitutions_exactly_reversible":True,
        "all_names_from_same_parent_seen_vocabulary":True,
        "all_visible_entity_names_verified_in_same_family_training_text":True,
        "selection_uses_model_outputs":False, "no_model_generation":True, "no_training":True,
        "length_maxima":{c:{"prompt":max(r["prompt_tokens"] for r in length_rows if r["condition"]==c),
                             "target_eos":max(r["target_tokens_including_eos"] for r in length_rows if r["condition"]==c)}
                         for c in CONDITIONS},
        "negative_test_count":len(checks), "source_files_sha256":source_hashes,
        "files_sha256":{p.name:file_sha(p) for p in sorted(args.out.iterdir()) if p.is_file()},
        "scope": "paired development diagnostic; known names remapped within each parent and premise order changed separately; not new held-out official R1 test",
        "limitations": [
            "Same numeric graph and answer across conditions; these are repeated measurements, not independent problems.",
            "Entity condition changes name-to-quantity binding using familiar names, not new vocabulary.",
            "Original premise order was already randomized by official generator; this tests robustness to a second order.",
            "Token lengths may differ by entity occurrence frequencies and sequence order; no strict token-count matching is claimed.",
        ],
    }
    save_json(args.out/"surface_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
