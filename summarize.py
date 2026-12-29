import json, glob, re, collections, statistics as st, os

def mean_std(v):
    return f"{st.mean(v):.4f} ± {st.stdev(v):.4f}" if len(v) > 1 else f"{v[0]:.4f}"

def encoder(folder):
    g = collections.defaultdict(list)
    for p in sorted(glob.glob(f"{folder}/enc_real_*_seed*.json")):
        m = re.match(r".*enc_real_(.+)_seed(\d+)\.json", p)
        g[m.group(1)].append(json.load(open(p))["acc"])
    return g

new, old = encoder("results"), encoder("_archive_old/results")
print("ENCODER accuracy (new run | archived run)")
for k in sorted(new):
    o = f"{mean_std(old[k])} (n={len(old[k])})" if k in old else "-"
    print(f"  {k:12s} {mean_std(new[k])} (n={len(new[k])})   |   {o}")

g = collections.defaultdict(list)
for p in sorted(glob.glob("results/encdec3_*_seed*.json")):
    d = json.load(open(p)); g[d["run"].rsplit("_seed", 1)[0]].append(d)
if g:
    print("\nENCODER-DECODER test exact-match (baseline 'last number' shown for reference)")
    for k, ds in sorted(g.items()):
        print(f"  {k:28s} {mean_std([d['test_em'] for d in ds])} (n={len(ds)})  wrong-source {mean_std([d['wrong_source_em'] for d in ds])}  baseline {ds[0]['baseline_last_number']:.3f}")

g = collections.defaultdict(list)
for p in sorted(glob.glob("results/decoder_refined/*_seed*.json")):
    d = json.load(open(p)); g[d["gate"]].append(d)
if g:
    print("\nDECODER (refined) test perplexity, greedy exact-match, params")
    for k in ["none", "headwise", "elementwise"]:
        if k in g:
            ds = g[k]
            print(f"  {k:12s} ppl {mean_std([d['test_full']['perplexity'] for d in ds])}  "
                  f"EM {mean_std([d['generation']['exact_match'] for d in ds])}  params {ds[0]['params']:,}  (n={len(ds)})")
