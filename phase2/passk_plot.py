"""pass@k and majority-vote curves, base vs adapted.   python phase2/passk_plot.py base lora"""
import sys, json, math, random
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
names = sys.argv[1:] or ["base", "lora"]; KS = [1, 4, 16, 64]
R = {n: json.load(open(f"results/passk_{n}.json")) for n in names}
def passk(c, n, k): return 1.0 if n - c < k else 1 - math.comb(n - c, k) / math.comb(n, k)
def pass_curve(res, key, ks):
    P = res["problems"]; out = []
    for k in ks:
        vals = [passk(sum(x == p["gold"] for x in p[key]), len(p[key]), k) for p in P if len(p[key]) >= k]
        out.append(sum(vals) / len(vals) if vals else float("nan"))
    return out
def cons_curve(res, key, ks, draws=60):
    rng = random.Random(0); P = res["problems"]; out = []
    for k in ks:
        hit = []
        for p in P:
            n = len(p[key])
            if n < k: continue
            ok = 0
            for _ in range(draws):
                votes = Counter(x for x in rng.sample(p[key], k) if x is not None)
                ok += bool(votes) and votes.most_common(1)[0][0] == p["gold"]
            hit.append(ok / draws)
        out.append(sum(hit) / len(hit) if hit else float("nan"))
    return out
col = {n: c for n, c in zip(names, ["#8FB8C0", "#E36414", "#0F4C5C"])}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for j, (key, title) in enumerate([("strict", "answer inside <answer> tags"), ("lenient", "last number in the text")]):
    print(f"\n{title}   ({len(next(iter(R.values()))['problems'])} problems, n = {len(next(iter(R.values()))['problems'][0]['strict'])} samples each)")
    print(f"{'':10s}" + "".join(f"pass@{k:<6d}" for k in KS) + "".join(f"cons@{k:<6d}" for k in KS[1:]))
    for n, res in R.items():
        pc, cc = pass_curve(res, key, KS), cons_curve(res, key, KS)
        print(f"{n:10s}" + "".join(f"{v:<12.3f}" for v in pc) + "".join(f"{v:<11.3f}" for v in cc[1:]))
        ax[j].plot(KS, pc, marker="o", label=f"{n} pass@k", color=col[n]); ax[j].plot(KS, cc, marker="s", ls="--", label=f"{n} cons@k", color=col[n], alpha=0.6)
    ax[j].set_xscale("log", base=2); ax[j].set_xticks(KS); ax[j].set_xticklabels(KS); ax[j].set_ylim(0, 1.02)
    ax[j].set_xlabel("k samples"); ax[j].set_ylabel("fraction of problems solved"); ax[j].set_title(title, fontsize=10); ax[j].legend(fontsize=8)
for n, res in R.items():
    P = res["problems"]; print(f"{n}: avg generated tokens {sum(sum(p['tokens']) / len(p['tokens']) for p in P) / len(P):.0f}; "
                               f"problems solved at least once (lenient, all samples): {sum(any(x == p['gold'] for x in p['lenient']) for p in P)}/{len(P)}")
plt.tight_layout(); plt.savefig("figures/passk.png", dpi=160); print("saved figures/passk.png")
