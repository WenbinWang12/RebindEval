"""Download and build every panel-2 dataset once, serially, before any model is evaluated.

Panel 2 first failed with HTTP 429 from hf-mirror: four workers each fetched the same seven
datasets at once, and the flock in run_panel2_v2.sh serializes only the MODEL downloads. The fix is
to warm the cache here, under one process, and let the four GPU workers read it.

It also records, per task, whether the data is reachable at all. `EleutherAI/arithmetic` resolved
against huggingface.co rather than the mirror in the first attempt, so a task that cannot be built
here must be dropped from the panel rather than discovered 36 models later.

Usage: python extbench_precache.py            (uses the tasks of panel 2)
Writes PRECACHE.json next to itself: task -> ok/why, and the document count for the ones that work.
"""
import json
import os
import sys
import time
import traceback

TASKS = ["triviaqa", "nq_open", "webqs", "wikitext",
         "arithmetic_2ds", "arithmetic_3da", "logiqa"]

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_DATASETS_TRUST_REMOTE_CODE", "1")

from lm_eval.tasks import TaskManager, get_task_dict  # noqa: E402

out = {}
tm = TaskManager()
for t in TASKS:
    for attempt in (1, 2, 3):
        try:
            td = get_task_dict([t], tm)
            # walk whatever nesting get_task_dict returns and count the scored split
            def leaves(d):
                for v in d.values():
                    if isinstance(v, dict):
                        yield from leaves(v)
                    elif v is not None:
                        yield v
            n = 0
            for obj in leaves(td) if isinstance(td, dict) else [td]:
                docs = (obj.eval_docs if hasattr(obj, "eval_docs") else None)
                if docs is not None:
                    n += len(docs)
            out[t] = {"ok": True, "docs": n, "attempts": attempt}
            print("OK   %-16s %6d docs (attempt %d)" % (t, n, attempt), flush=True)
            break
        except Exception as e:
            why = "%s: %s" % (type(e).__name__, str(e)[:200])
            if attempt == 3:
                out[t] = {"ok": False, "why": why}
                print("FAIL %-16s %s" % (t, why), flush=True)
                traceback.print_exc(limit=2)
            else:
                print("retry %-14s attempt %d: %s" % (t, attempt, why[:120]), flush=True)
                time.sleep(45)

here = os.path.dirname(os.path.abspath(__file__))
json.dump(out, open(os.path.join(here, "PRECACHE.json"), "w"), indent=1)
ok = [t for t in TASKS if out.get(t, {}).get("ok")]
print("\nusable: %d of %d -> %s" % (len(ok), len(TASKS), ",".join(ok)))
print("drop  : %s" % (",".join(t for t in TASKS if t not in ok) or "none"))
sys.exit(0 if ok else 1)
