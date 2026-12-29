"""Compare two Phase 2 evaluation runs with a paired exact test.
   python phase2/compare.py base lora            # reads results/phase2_base.json and results/phase2_lora.json"""
import sys, json, math
a_name, b_name = sys.argv[1], sys.argv[2]
A = json.load(open(f"results/phase2_{a_name}.json")); B = json.load(open(f"results/phase2_{b_name}.json"))
n = A["n"]; assert n == B["n"]

def mcnemar(x, y):                      # exact two-sided binomial test on the discordant pairs
    b = sum(p and not q for p, q in zip(x, y)); c = sum(q and not p for p, q in zip(x, y)); m = b + c
    if m == 0: return b, c, 1.0
    k = min(b, c); p = 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m
    return b, c, min(1.0, p)

print(f"{'':32s}{a_name:>12s}{b_name:>12s}")
for key, label in [("strict", "accuracy, strict tag"), ("lenient", "accuracy, last number"), ("format", "format compliance"),
                   ("truncated", "never closed </answer>")]:
    print(f"{label:32s}{A[key]:12.3f}{B[key]:12.3f}")
for key, label in [("think_tokens", "avg reasoning tokens"), ("total_tokens", "avg total tokens")]:
    print(f"{label:32s}{A[key]:12.0f}{B[key]:12.0f}")
for key, label in [("strict", "strict acc per 1000 tokens"), ("lenient", "last-number acc per 1000 tokens")]:
    print(f"{label:32s}{1000 * A[key] / A['total_tokens']:12.2f}{1000 * B[key] / B['total_tokens']:12.2f}")
cap = lambda R: sum(s["total_tokens"] >= 780 for s in R["per_sample"]) / n
print(f"{'outputs near the 800-token cap':32s}{cap(A):12.3f}{cap(B):12.3f}   (approximate; tokens are re-counted from text)")
print("\npaired exact (McNemar) tests, same 150 problems")
for key in ["strict", "lenient"]:
    x = [s[key] for s in A["per_sample"]]; y = [s[key] for s in B["per_sample"]]
    b, c, p = mcnemar(x, y)
    print(f"  {key:8s} only {a_name} right: {b:3d}   only {b_name} right: {c:3d}   p = {p:.4f}")
