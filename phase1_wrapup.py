"""Phase 1 wrap-up: (1) descriptive table, (2) training-curve diagnostics, (3) encoder-decoder error types.
   python phase1_wrapup.py"""
import json, glob, re, os, collections, statistics as st

def ms(v):
    return f"{st.mean(v):.4f} ± {st.stdev(v):.4f}" if len(v) > 1 else (f"{v[0]:.4f}" if v else "-")
def load(pattern):
    return [json.load(open(p)) for p in sorted(glob.glob(pattern))]

# ------------------------------------------------------------------ 1. descriptive table
print("=" * 78); print("1. DESCRIPTIVE TABLE (each model is scored on its OWN task and metric)"); print("=" * 78)
rows = []
enc = load("results/enc_real_a_seed*.json")
params = None
if os.path.exists("logs/enc_a_0.log"):
    m = re.search(r"params:\s*([\d,]+)", open("logs/enc_a_0.log").read())
    params = int(m.group(1).replace(",", "")) if m else None
if enc: rows.append(("Encoder (design A)", "classify math/code/logic", params, "accuracy " + ms([d["acc"] for d in enc]), len(enc)))
for g in ["none", "headwise", "elementwise"]:
    ds = load(f"results/decoder_refined/{g}_full_seed*.json")
    if ds: rows.append((f"Decoder, {g} gate", "next-token LM on GSM8K traces", ds[0]["params"],
                        "test perplexity " + ms([d["test_full"]["perplexity"] for d in ds]), len(ds)))
for tag, label in [("plain_none", "Enc-dec, plain"), ("ptr_none", "Enc-dec, pointer"), ("ptr_rev_none", "Enc-dec, pointer+reversed")]:
    ds = load(f"results/encdec3_{tag}_seed*.json")
    if ds: rows.append((label, "trace -> final answer", ds[0]["params"], "test exact-match " + ms([d["test_em"] for d in ds]), len(ds)))
print(f"{'model':28s}{'task':32s}{'params':>12s}   metric (mean ± std)            n")
for r in rows:
    print(f"{r[0]:28s}{r[1]:32s}{(f'{r[2]:,}' if r[2] else '?'):>12s}   {r[3]:30s} {r[4]}")
b = load("results/encdec3_ptr_rev_none_seed*.json") or load("results/encdec3_*_seed0.json")
if b: print(f"\nreference baseline for the enc-dec task, 'last number in the trace': {b[0]['baseline_last_number']:.3f}")
print("training time: read the start/done timestamps in the lane output (encoder runs took about 3 s each).")

# ------------------------------------------------------------------ 2. curves
print("\n" + "=" * 78); print("2. TRAINING-CURVE DIAGNOSTICS (seed 0 of each model)"); print("=" * 78)
def curve_row(name, tr, dv, best_epoch=None):
    best = min(range(len(dv)), key=lambda i: dv[i])
    print(f"{name:28s} epochs {len(tr):2d}  train {tr[0]:.3f}->{tr[-1]:.3f}  dev min {dv[best]:.3f} @ep{best + 1}  "
          f"dev final {dv[-1]:.3f}  (final dev - final train = {dv[-1] - tr[-1]:+.3f};  dev rose {dv[-1] - dv[best]:+.3f} after its minimum)")
d = load("results/enc_real_a_seed0.json")
if d: curve_row("Encoder (design A)", d[0]["train_loss"], d[0]["val_loss"])
for g in ["none", "headwise", "elementwise"]:
    d = load(f"results/decoder_refined/{g}_full_seed0.json")
    if d: curve_row(f"Decoder, {g}", d[0]["train_curve"], d[0]["dev_curve"])
for tag in ["plain_none", "ptr_none", "ptr_rev_none"]:
    d = load(f"results/encdec3_{tag}_seed0.json")
    if d: curve_row(f"Enc-dec, {tag}", d[0]["train_curve"], d[0]["dev_curve"])
print("\nHow to read: a large positive (dev - train) gap with dev rising after its minimum = overfitting;")
print("both losses still high and flat = underfitting. Write one sentence per model from these numbers.")

# ------------------------------------------------------------------ 3. error types
print("\n" + "=" * 78); print("3. ENCODER-DECODER ERROR TYPES (up to 30 saved errors per run)"); print("=" * 78)
def nums(text): return set(re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")))
def kind(e):
    g, p = e["gold"], e["pred"]
    if p == "": return "empty output"
    if p in nums(e["src_tail"]) and p != g: return "copied a different number from the trace"
    if len(p) == len(g) and sum(a != b for a, b in zip(p, g)) <= 2: return "digit slip (same length, <=2 digits wrong)"
    if len(p) != len(g) and (p.startswith(g) or g.startswith(p) or p.endswith(g) or g.endswith(p)): return "right digits, wrong length"
    return "other"
for tag in ["plain_none", "ptr_none", "ptr_rev_none"]:
    errs = [e for d in load(f"results/encdec3_{tag}_seed*.json") for e in d["errors"]]
    if not errs: continue
    c = collections.Counter(kind(e) for e in errs)
    print(f"\n{tag}  ({len(errs)} errors sampled)")
    for k, v in c.most_common(): print(f"   {v / len(errs):5.1%}  {k}")
    ex = [e for e in errs if kind(e) == c.most_common(1)[0][0]][:2]
    for e in ex: print(f"      e.g. gold {e['gold']!r}  predicted {e['pred']!r}   ...{e['src_tail'][-60:]!r}")
print("\nNote: the saved errors are the first 30 per run, so treat the percentages as a sample, not exact rates.")
