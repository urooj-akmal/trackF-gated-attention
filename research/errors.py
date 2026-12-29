"""Failure categories and paired flips between two arms, for the qualitative analysis.
   python research/errors.py research_results/full_off_s0.json research_results/full_headwise_s0.json"""
import json, sys
def kind(p):
    if p["strict"]: return "correct"
    if p["rep4"] > 0.3: return "repetition loop"
    if p["truncated"]: return "never closed </answer>"
    if p["lenient"]: return "right number, wrong format"
    return "wrong number, well-formed" if p["format"] else "wrong number, bad format"
A, B = (json.load(open(x)) for x in sys.argv[1:3])
for r in (A, B):
    c = {}
    for p in r["per_sample"]: c[kind(p)] = c.get(kind(p), 0) + 1
    print(r["name"], dict(sorted(c.items(), key=lambda kv: -kv[1])))
for label, cond in [("fixed by second run", lambda a, b: not a["lenient"] and b["lenient"]),
                    ("broken by second run", lambda a, b: a["lenient"] and not b["lenient"])]:
    idx = [i for i, (a, b) in enumerate(zip(A["per_sample"], B["per_sample"])) if cond(a, b)]
    print(f"\n{label}: {len(idx)} problems, indices {idx[:20]}")
    for i in idx[:3]:
        for r in (A, B): print(f"--- problem {i}, {r['name']} (ends): ...{r['per_sample'][i]['text'][-400:]}")
