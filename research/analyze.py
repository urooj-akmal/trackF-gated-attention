"""Seed-averaged, problem-paired bootstrap comparisons.  python research/analyze.py [--suffix _ctx4000]"""
import argparse, glob, json, random, statistics as st
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="research_results"); ap.add_argument("--suffix", default="")
args = ap.parse_args()
ARMS = ["full_off", "full_headwise", "noqk_off", "noqk_headwise", "full_constant"]
runs = {a: [json.load(open(p)) for p in sorted(glob.glob(f"{args.dir}/{a}_s[0-9]{args.suffix}.json"))] for a in ARMS}
runs = {a: r for a, r in runs.items() if r}
assert runs, "no result files found"

def per_problem(a, k):                                   # average over seeds, one value per problem
    cols = [[float(p[k]) for p in r["per_sample"]] for r in runs[a]]
    assert len({len(c) for c in cols}) == 1
    return [sum(v) / len(v) for v in zip(*cols)]

def boot(d, B=10000):
    rng = random.Random(0); n = len(d)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return sum(d) / n, means[int(.025 * B)], means[int(.975 * B)]

keys = ["strict", "lenient", "format", "truncated", "tokens", "rep4"]
if all("nll" in x for r in runs.values() for x in r): keys.append("nll")
print("arm              seeds " + "".join(f"{k:>16s}" for k in keys))
for a, r in runs.items():
    cells = [f"{st.mean(x[k] for x in r):8.3f}±{(st.stdev(x[k] for x in r) if len(r) > 1 else 0):6.3f}" for k in keys]
    print(f"{a:16s} {len(r):5d} " + " ".join(f"{c:>15s}" for c in cells))

print("\nPaired differences with 95% bootstrap intervals over problems (seed variation shown above, not in the interval)")
diff = lambda a, b, k: [x - y for x, y in zip(per_problem(a, k), per_problem(b, k))]
for label, a, b in [("gate effect, Q/K trainable", "full_headwise", "full_off"),
                    ("gate effect, Q/K frozen", "noqk_headwise", "noqk_off"),
                    ("input dependence", "full_headwise", "full_constant")]:
    if a in runs and b in runs:
        for k in [k for k in ("nll", "lenient", "strict", "rep4") if k in keys]:
            m, lo, hi = boot(diff(a, b, k)); print(f"  {label:28s} {k:8s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
if all(a in runs for a in ARMS[:4]):
    for k in [k for k in ("nll", "lenient", "strict", "rep4") if k in keys]:
        d = [x - y for x, y in zip(diff("full_headwise", "full_off", k), diff("noqk_headwise", "noqk_off", k))]
        m, lo, hi = boot(d); print(f"  interaction (gate x Q/K)     {k:8s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
print("\nSinks (raw softmax / gate-weighted), mean over seeds")
for a, r in runs.items():
    print(f"  {a:16s}", {L: (round(st.mean(x['sinks'][L]['raw_mean'] for x in r), 3),
                           round(st.mean(x['sinks'][L]['effective_mean'] for x in r), 3)) for L in r[0]["sinks"]})

pk = {a: [json.load(open(p))["passk"] for p in sorted(glob.glob(f"{args.dir}/{a}_s[0-9]_passk.json"))] for a in ARMS}
if not args.suffix and any(pk.values()):
    print("\npass@k on the hard subset, mean over seeds")
    for a, r in pk.items():
        if r: print(f"  {a:16s}", {m: {k: round(st.mean(x[m][k] for x in r), 3) for k in r[0][m]} for m in ("strict", "lenient")})
off = {n: f"{args.dir}/official_{n}.json" for n in ("baseline", "gate_headwise", "gate_elementwise")}
import os
if not args.suffix and all(os.path.exists(p) for p in off.values()):
    R = {n: json.load(open(p)) for n, p in off.items()}
    print("\nOfficial 1B checkpoints on GSM8K (one checkpoint each)")
    for n, r in R.items(): print(f"  {n:18s} acc {r['accuracy']:.4f}  nll {r['nll']:.4f}  params {r['params']:,}")
    for n in ("gate_headwise", "gate_elementwise"):
        for k in ("correct", "nll"):
            m, lo, hi = boot([float(a[k]) - float(b[k]) for a, b in zip(R[n]["per_sample"], R["baseline"]["per_sample"])])
            print(f"  {n} - baseline  {k:8s} {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
