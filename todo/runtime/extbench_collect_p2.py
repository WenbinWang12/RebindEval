"""Collect PANEL 2 of the external-benchmark campaign into one table.

WHY PANEL 2 EXISTS. Panel 1 answered the wrong question. Across 22 models its twelve tasks
correlate 0.69 on average (50 of 66 pairs above 0.70), so they all load on one factor -- general
ability -- and a model that is better overall looks better on all twelve. Panel 2 picks tasks that
load on ONE thing each, so a difference can be attributed:

  parametric memory  triviaqa, nq_open, webqs   closed-book recall, no reasoning step
  language modelling wikitext                   continuous; cannot floor at an MC chance level
  pure procedure     arithmetic_2ds, arithmetic_3da

Whether that worked is not assumed here: this script recomputes the same mean |r| for panel 2 and
prints it next to panel 1's, so the claim "panel 2 decorrelates the tasks" is checked rather than
asserted. If panel 2 correlates just as highly, that is the finding and it is written as such.

METRICS. The QA tasks are generate_until and report exact_match; wikitext reports word_perplexity,
byte_perplexity and bits_per_byte; the arithmetic tasks report acc. There is no acc_norm anywhere
in panel 2, so panel 1's "acc_norm where defined, else acc" rule does not apply and is not reused.
Perplexity is LOWER-is-better, which flips the sign of every difference column, so direction is
carried through HIGHER_IS_BETTER rather than by hand at each call site.

LAYOUT. Panel 2 writes two lm-eval passes per model, into <key>-p2/qa/*/results*.json and
<key>-p2/rest/*/results*.json -- one directory level deeper than panel 1, and split across two
files that must be merged.

Usage: python -I extbench_collect_p2.py <report root> [out dir]
"""
import glob
import itertools
import json
import math
import os
import sys

ROOT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else ROOT

# (task, metric) in report order, grouped by the construct each is meant to isolate.
GROUPS = [("parametric memory", [("triviaqa", "exact_match"), ("nq_open", "exact_match"),
                                 ("webqs", "exact_match")]),
          ("language modelling", [("wikitext", "word_perplexity"),
                                  ("wikitext", "bits_per_byte")]),
          ("pure procedure", [("arithmetic_2ds_local", "acc"), ("arithmetic_3da_local", "acc")])]
COLUMNS = [tm for _, g in GROUPS for tm in g]
HIGHER_IS_BETTER = {"exact_match": True, "acc": True,
                    "word_perplexity": False, "byte_perplexity": False, "bits_per_byte": False}
HEAD = {"exact_match": "EM", "acc": "acc", "word_perplexity": "ppl", "bits_per_byte": "bpb"}
SIZES = ["130m", "300m", "520m", "1.2b"]
QA_LIMIT = 2000          # as run; recorded so the n behind exact_match is not lost

# Panel 1's redundancy is RECOMPUTED here rather than quoted. Two different figures for it are in
# circulation -- 0.69 (22 models, 12 tasks, 66 pairs) in run_panel2_v2.sh's header and 0.79 (36
# models, the 11 informative tasks, 55 pairs) in EXTBENCH_PROGRESS_20261202.md -- because they used
# different model and task subsets. Comparing panel 2's number against either would be comparing
# against a differently-drawn sample. So panel 1 is re-measured below with the SAME function, on
# the SAME models, and both panels are reported raw and within-scale.
PANEL1_TASKS = ["lambada_openai", "sciq", "piqa", "arc_easy", "hellaswag", "openbookqa",
                "wsc273", "winogrande", "boolq", "arc_challenge", "copa", "commonsense_qa"]


def read_one(key):
    """Merge the qa and rest passes of one -p2 cell. None if neither produced a result file."""
    merged, files = {}, []
    for sub in ("qa", "rest"):
        found = sorted(glob.glob(os.path.join(ROOT, key + "-p2", sub, "*", "results*.json")))
        if found:
            files.append(found[-1])          # newest wins: a retried pass supersedes its failure
    for f in files:
        merged.update(json.load(open(f)).get("results") or {})
    if not merged:
        return None
    out = {}
    for task, metrics in merged.items():
        rec = {}
        for key_with_filter, val in metrics.items():
            name = key_with_filter.partition(",")[0]
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                rec[name] = val
        if rec:
            out[task] = rec
    return out or None


def pick(rec, task, metric):
    if rec is None or task not in rec:
        return None
    return rec[task].get(metric)


def fmt(v, metric):
    if v is None:
        return "--"
    return "%.1f" % v if metric == "word_perplexity" else "%.3f" % v


def diff(a, b, metric):
    """a - b, signed so POSITIVE always means 'a is better', whatever the metric's direction."""
    if a is None or b is None:
        return None
    d = a - b
    return d if HIGHER_IS_BETTER.get(metric, True) else -d


def fmt_diff(d, metric):
    """Points for the bounded 0-1 metrics; raw units for perplexity, where x100 would be noise."""
    if d is None:
        return "--"
    if metric in ("word_perplexity", "byte_perplexity"):
        return "%+.2f" % d
    return "%+.1f" % (100 * d)


def size_of(key):
    """The model scale in a key like vt-520m-padamw-fmuon or pre-muon-1.2b."""
    for s in SIZES:
        if "-%s-" % s in key or key.endswith("-%s" % s):
            return s
    return None


def mean_abs_r(data, columns, within_size=False):
    """Mean |Pearson r| over task pairs, across models having both values.

    TWO THINGS THIS DELIBERATELY DOES NOT DO, because either would answer an easier question:

    1. It never correlates a task with itself. wikitext contributes both word_perplexity and
       bits_per_byte, and bpb is a monotone transform of perplexity, so their |r| is ~1 by
       construction. Counting it would inflate the panel's redundancy with an arithmetic identity
       and make panel 2 look worse than it is.
    2. With within_size, each metric is centred inside its own scale group before correlating.
       These models span 130M to 1.2B, and scale moves every benchmark at once, so raw correlations
       mostly measure "bigger models are better at everything". The contrasts this panel is
       actually read for -- fine-tuned minus its source, Muon minus AdamW -- are all WITHIN a scale,
       so the within-scale correlation is the one that says whether those contrasts are separable.
    """
    vals = {tm: {k: pick(data[k], tm[0], tm[1]) for k in data} for tm in columns}
    if within_size:
        centred = {}
        for tm, per_model in vals.items():
            out = {}
            for s in SIZES:
                grp = {k: v for k, v in per_model.items() if v is not None and size_of(k) == s}
                if len(grp) < 2:
                    continue
                mu = sum(grp.values()) / len(grp)
                out.update({k: v - mu for k, v in grp.items()})
            centred[tm] = out
        vals = centred
    rs = []
    for x, y in itertools.combinations(columns, 2):
        if x[0] == y[0]:
            continue                        # same task, two metrics of it: not an empirical fact
        pairs = [(vals[x][k], vals[y][k]) for k in data
                 if vals[x].get(k) is not None and vals[y].get(k) is not None]
        if len(pairs) < 3:
            continue
        n = len(pairs)
        mx = sum(p[0] for p in pairs) / n
        my = sum(p[1] for p in pairs) / n
        sx = math.sqrt(sum((p[0] - mx) ** 2 for p in pairs))
        sy = math.sqrt(sum((p[1] - my) ** 2 for p in pairs))
        if sx == 0 or sy == 0:
            continue
        rs.append(abs(sum((p[0] - mx) * (p[1] - my) for p in pairs) / (sx * sy)))
    return (sum(rs) / len(rs), len(rs)) if rs else (float("nan"), 0)


def load_panel1(panel2_data):
    """Panel 1's redundancy, measured the same way on the same models. None if its table is absent.

    Restricted to the models panel 2 has, so the two numbers differ only in which TASKS were run,
    which is the thing the panel redesign changed.
    """
    path = os.path.join(ROOT, "EXTBENCH_RESULTS.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        models = (json.load(f).get("models") or {})
    data = {k: v for k, v in models.items() if k in panel2_data and v}
    if len(data) < 3:
        return None
    cols = [(t, "value") for t in PANEL1_TASKS]
    r, n = mean_abs_r(data, cols)
    rw, nw = mean_abs_r(data, cols, within_size=True)
    return r, n, rw, nw


def main():
    keys = sorted(os.path.basename(os.path.dirname(p))[:-len("-p2")]
                  for p in glob.glob(os.path.join(ROOT, "*-p2", "DONE")))
    data = {k: read_one(k) for k in keys}
    data = {k: v for k, v in data.items() if v}
    if not data:
        raise SystemExit("no completed -p2 cell has a results file under %s" % ROOT)

    head = ["%s %s" % (t.replace("_local", "").replace("_", " "), HEAD[m]) for t, m in COLUMNS]
    bar = "|" + "---|" * (len(COLUMNS) + 1)

    L = ["# External benchmarks, panel 2: tasks chosen to load on one construct each", "",
         "Models with results: %d of 36." % len(data), "",
         "Panel 1 could not separate anything: its twelve tasks all load on general ability, so a",
         "model that is better overall looks better on every one. Panel 2 groups three constructs",
         "(the redundancy of both panels is re-measured at the bottom of this file):", ""]
    for g, tasks in GROUPS:
        L.append("* **%s** -- %s" % (g, ", ".join(t.replace("_local", "") for t, _ in tasks)))
    L += ["",
          "QA tasks are generate_until, capped at %d documents (SE about 0.4 points at the observed"
          % QA_LIMIT,
          "accuracies -- far finer than any difference this panel could resolve). wikitext and the",
          "arithmetic tasks are scored in full. Perplexity is lower-is-better; every difference",
          "column below is signed so POSITIVE means better, for every metric.", "",
          "## Raw scores", "",
          "| model | " + " | ".join(head) + " |", bar]
    for k in sorted(data):
        L.append("| %s | " % k + " | ".join(fmt(pick(data[k], t, m), m) for t, m in COLUMNS) + " |")

    L += ["", "## Fine-tuned minus its own pretrained source", "",
          "Negative means fine-tuning on the narrow synthetic task cost that capability.", "",
          "| model | " + " | ".join(head) + " |", bar]
    for pfx in ("vt", "ig"):
        for s in SIZES:
            for p in ("adamw", "muon"):
                for f in ("adamw", "muon"):
                    k, base = "%s-%s-p%s-f%s" % (pfx, s, p, f), "pre-%s-%s" % (p, s)
                    if k not in data or base not in data:
                        continue
                    L.append("| %s | " % k + " | ".join(
                        fmt_diff(diff(pick(data[k], t, m), pick(data[base], t, m), m), m)
                        for t, m in COLUMNS) + " |")

    L += ["", "## Muon-fine-tuned minus AdamW-fine-tuned, same source", "",
          "The external analogue of the paper's rebinding interaction. The paper's account predicts",
          "no reliable difference here: the rebinding deficit is specific to re-reading operands",
          "through new bindings, not a loss of general ability, parametric memory or arithmetic.", "",
          "| task/size/source | " + " | ".join(head) + " |", bar]
    for pfx in ("vt", "ig"):
        for s in SIZES:
            for p in ("adamw", "muon"):
                km, ka = "%s-%s-p%s-fmuon" % (pfx, s, p), "%s-%s-p%s-fadamw" % (pfx, s, p)
                if km not in data or ka not in data:
                    continue
                L.append("| %s %s %s-source | " % (pfx, s, p) + " | ".join(
                    fmt_diff(diff(pick(data[km], t, m), pick(data[ka], t, m), m), m)
                    for t, m in COLUMNS) + " |")

    # Did panel 2 actually do what it was built to do? Panel 1 is re-measured the same way, on the
    # same models, so the comparison is not against a differently-drawn sample.
    r, npairs = mean_abs_r(data, COLUMNS)
    rw, nw = mean_abs_r(data, COLUMNS, within_size=True)
    p1 = load_panel1(data)
    L += ["", "## Did panel 2 decorrelate the tasks?", "",
          "Panel 1 is re-measured here with the same function on the same models, rather than",
          "quoted: the figures in circulation for it (0.69 and 0.79) come from different model and",
          "task subsets, so neither is comparable to panel 2's as drawn. Neither panel counts a",
          "task against itself -- wikitext's perplexity and its bits-per-byte correlate at ~1 by",
          "arithmetic, not by evidence.", "",
          "| panel | models | mean \\|r\\| raw | mean \\|r\\| within scale | pairs |",
          "|---|---:|---:|---:|---:|",
          "| **2** (this one) | %d | **%.2f** | **%.2f** | %d |" % (len(data), r, rw, npairs)]
    if p1 is not None:
        r1, n1, rw1, _ = p1
        L.append("| 1 (same models, same method) | %d | %.2f | %.2f | %d |"
                 % (len(data), r1, rw1, n1))
    else:
        L.append("| 1 | -- | not recomputed: EXTBENCH_RESULTS.json not found next to this report | | |")
    L += ["",
          "The raw column is dominated by scale: these models span 130M to 1.2B, and scale moves",
          "every benchmark at once, so pooled correlations mostly restate 'bigger is better at",
          "everything'. Every contrast this panel is read for -- fine-tuned minus its own source,",
          "Muon-fine-tuned minus AdamW-fine-tuned -- lives WITHIN one scale, so the within-scale",
          "column is the one that decides whether those contrasts are separable.", ""]
    # The verdict is comparative: panel 2 exists ONLY to be less redundant than panel 1, so an
    # absolute threshold would let it pass while being worse than the thing it replaced.
    if p1 is None:
        L += ["Panel 1 could not be re-measured here, so no comparison is made. Re-run",
              "extbench_collect.py first to write EXTBENCH_RESULTS.json next to this report."]
    elif rw > p1[2] + 0.02:
        L += ["**No -- panel 2 is MORE redundant than the panel it replaced.** Within a scale its",
              "tasks correlate at %.2f against panel 1's %.2f, so the redesign did not achieve"
              % (rw, p1[2]),
              "what it was built for, and a difference on one of its columns is no more",
              "attributable to the construct that column names than panel 1's was.", "",
              "This is the outcome, not the hoped-for one, and it should be stated wherever panel 2",
              "is cited. Two things to weigh before concluding the construct separation is",
              "impossible rather than merely unachieved here:", "",
              "* Panel 2 rests on %d task pairs against panel 1's %d, so its estimate is the"
              % (npairs, p1[1]),
              "  noisier of the two.",
              "* Both arithmetic tasks sit near the floor for most of these models (accuracies of a",
              "  few percent), and a near-floor column carries little signal to be separable with.",
              "  Panel 1's commonsense_qa was set aside for exactly this reason; the same objection",
              "  applies here and is not being applied selectively."]
    elif rw > p1[2] - 0.10:
        L += ["**No material improvement.** Within a scale panel 2's tasks correlate at %.2f against"
              % rw,
              "panel 1's %.2f -- the same picture within noise. Attribution to a single construct"
              % p1[2],
              "stays weak and should be hedged wherever this panel is cited."]
    else:
        L += ["**Yes, for the contrasts that matter.** Within a scale panel 2's tasks correlate at",
              "%.2f against panel 1's %.2f, so a within-scale difference on one column is more"
              % (rw, p1[2]),
              "attributable to the construct that column names than panel 1 allowed. The pooled",
              "column stays high only because scale is a common cause, which no choice of task",
              "could remove."]

    res = {"panel": 2, "models": {k: data[k] for k in sorted(data)},
           "columns": [{"task": t, "metric": m, "higher_is_better": HIGHER_IS_BETTER[m]}
                       for t, m in COLUMNS],
           "qa_limit": QA_LIMIT,
           "redundancy": {"panel2": {"mean_abs_r": r, "mean_abs_r_within_size": rw,
                                     "n_task_pairs": npairs, "n_models": len(data)},
                          "panel1_same_models_same_method":
                              None if p1 is None else
                              {"mean_abs_r": p1[0], "mean_abs_r_within_size": p1[2],
                               "n_task_pairs": p1[1], "n_models": len(data)},
                          "note": ("same function, same models, so the two differ only in which "
                                   "TASKS were run -- which is what the redesign changed")}}
    with open(os.path.join(OUT, "EXTBENCH_P2_RESULTS.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(OUT, "EXTBENCH_P2_RESULTS.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
