import json, os, re, html, random, hashlib
from collections import Counter
import numpy as np
from datasets import load_dataset

SEED = 0
LABELS = ["math", "code", "logic"]
BINS = [(8, 20), (20, 45), (45, 101)]   # short, medium, long (upper bound exclusive)
N_TRAIN_BIN, N_VAL_BIN, N_VAL_A = 300, 100, 300
LO, HI = 8, 100
OUT = "data"


def clean(t):
    for a, b in [("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"')]:
        t = t.replace(a, b)
    return re.sub(r"\s+", " ", t).strip()


def strip_html(h):
    h = re.sub(r"<pre.*?</pre>", " ", h, flags=re.S)
    h = re.sub(r"<[^>]+>", " ", h)
    return html.unescape(h)


def ok(t):
    if not (LO <= len(t.split()) <= HI) or "http" in t or "](" in t:
        return False
    ch = [c for c in t if not c.isspace()]
    return bool(ch) and sum(c.isalpha() for c in ch) / len(ch) >= 0.6


def collect(source, label, items, max_per_group=1):
    seen, per_g, kept, raw = set(), Counter(), [], 0
    for text, group in items:
        raw += 1
        text = clean(text)
        key = text.lower()
        if key in seen or per_g[group] >= max_per_group or not ok(text):
            continue
        seen.add(key)
        per_g[group] += 1
        gid = hashlib.md5((source + str(group)).encode()).hexdigest()[:10]
        kept.append({"text": text, "source": source, "label": label, "group": gid})
    print(f"{source:14s} raw {raw:7d}   kept {len(kept):6d}")
    return kept


def load_sources():
    S = {}
    g = load_dataset("openai/gsm8k", "main")["train"]
    S["gsm8k"] = collect("gsm8k", 0, ((q, i) for i, q in enumerate(g["question"])))

    sv = load_dataset("ChilleD/SVAMP")
    items, i = [], 0
    for sp in sv:
        for b, q in zip(sv[sp]["Body"], sv[sp]["Question"]):
            items.append((b.strip().rstrip(".") + ". " + q, i))
            i += 1
    S["svamp"] = collect("svamp", 0, items)

    so = load_dataset("koutch/stackoverflow_python", split="train").shuffle(seed=SEED).select(range(60000))
    S["stackoverflow"] = collect("stackoverflow", 1, (
        (ti + " " + strip_html(bo), qid)
        for ti, bo, qid in zip(so["title"], so["question_body"], so["question_id"])))

    ca = load_dataset("sahil2801/CodeAlpaca-20k")["train"]
    S["codealpaca"] = collect("codealpaca", 1, (
        ((ins + " " + inp).strip(), i) for i, (ins, inp) in enumerate(zip(ca["instruction"], ca["input"]))))

    mb = load_dataset("google-research-datasets/mbpp", "full")
    S["mbpp"] = collect("mbpp", 1, (
        (t, tid) for sp in mb for t, tid in zip(mb[sp]["text"], mb[sp]["task_id"])))

    f = load_dataset("tasksource/folio")
    S["folio"] = collect("folio", 2, (
        (p.replace("\n", " ") + " " + c, sid)
        for sp in f for p, c, sid in zip(f[sp]["premises"], f[sp]["conclusion"], f[sp]["story_id"])),
        max_per_group=3)

    p = load_dataset("tasksource/proofwriter", split="train").shuffle(seed=SEED).select(range(30000))
    S["proofwriter"] = collect("proofwriter", 2, ((t + " " + q, t) for t, q in zip(p["theory"], p["question"])))

    lq = load_dataset("tasksource/logiqa-2.0-nli")
    S["logiqa_nli"] = collect("logiqa_nli", 2, (
        (pr + " " + h, pr) for sp in lq for pr, h in zip(lq[sp]["premise"], lq[sp]["hypothesis"])),
        max_per_group=2)
    return S


def mix(pools, n, rng):
    pools = {s: rng.sample(r, len(r)) for s, r in pools.items() if r}
    take = {s: 0 for s in pools}
    left, active = n, list(pools)
    while left > 0 and active:
        share = max(1, left // len(active))
        for s in list(active):
            give = min(share, len(pools[s]) - take[s], left)
            take[s] += give
            left -= give
            if take[s] >= len(pools[s]):
                active.remove(s)
            if left == 0:
                break
    return [r for s in pools for r in pools[s][:take[s]]]


def build_binned(pools, n_bin, rng, name):
    out = []
    for lo, hi in BINS:
        per = {c: {s: [r for r in rows if lo <= len(r["text"].split()) < hi]
                   for s, rows in pools[c].items()} for c in range(3)}
        avail = [sum(len(v) for v in per[c].values()) for c in range(3)]
        k = min(n_bin, *avail)
        print(f"  [{name}] bin {lo}-{hi - 1}w  available per class {avail}  using {k}")
        for c in range(3):
            out += mix(per[c], k, rng)
    rng.shuffle(out)
    return out


def build_balanced(pools, n, rng):
    avail = [sum(len(v) for v in pools[c].values()) for c in range(3)]
    k = min(n, *avail)
    out = []
    for c in range(3):
        out += mix(pools[c], k, rng)
    rng.shuffle(out)
    return out


def split_groups(rows, frac, rng):
    groups = sorted({r["group"] for r in rows})
    rng.shuffle(groups)
    first = set(groups[:int(frac * len(groups))])
    return [r for r in rows if r["group"] in first], [r for r in rows if r["group"] not in first]


def length_ceiling(rows, width=5):
    t = {}
    for r in rows:
        t.setdefault(len(r["text"].split()) // width, Counter())[r["label"]] += 1
    return sum(max(c.values()) for c in t.values()) / len(rows)


def report(name, rows):
    print(f"\n[{name}] {len(rows)} rows")
    for c, ln in enumerate(LABELS):
        r = [x for x in rows if x["label"] == c]
        if not r:
            print(f"  {ln:5s} n=0")
            continue
        med = int(np.median([len(x["text"].split()) for x in r]))
        print(f"  {ln:5s} n={len(r):4d} median_words={med:3d} sources={dict(Counter(x['source'] for x in r))}")
    print(f"  length-only ceiling (5-word bins, fit on itself): {length_ceiling(rows):.3f}")


def leaks(tr, va):
    t = len({x["text"].lower() for x in tr} & {x["text"].lower() for x in va})
    g = len({x["group"] for x in tr} & {x["group"] for x in va})
    return t, g


def save(name, rows):
    with open(f"{OUT}/{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(SEED)
    S = load_sources()
    P = lambda spec: {c: {s: S[s] for s in spec[c]} for c in range(3)}

    A_TR = {0: ["gsm8k"], 1: ["stackoverflow", "codealpaca"], 2: ["logiqa_nli", "proofwriter"]}
    A_VA = {0: ["svamp"], 1: ["mbpp"], 2: ["folio"]}
    ALL = {0: ["gsm8k", "svamp"], 1: ["stackoverflow", "codealpaca", "mbpp"],
           2: ["folio", "proofwriter", "logiqa_nli"]}

    print()
    a_tr = build_binned(P(A_TR), N_TRAIN_BIN, rng, "A train")
    a_va = build_balanced(P(A_VA), N_VAL_A, rng)

    tr_pool = {c: {} for c in range(3)}
    va_pool = {c: {} for c in range(3)}
    for c in range(3):
        for s in ALL[c]:
            tr_pool[c][s], va_pool[c][s] = split_groups(S[s], 0.75, rng)
    b_tr = build_binned(tr_pool, N_TRAIN_BIN, rng, "B train")
    b_va = build_binned(va_pool, N_VAL_BIN, rng, "B val")

    for name, tr, va in [("design_a", a_tr, a_va), ("design_b", b_tr, b_va)]:
        report(name + " train", tr)
        report(name + " val", va)
        t, g = leaks(tr, va)
        print(f"  leaks train/val: exact-text {t}, same-group {g}")
        save(name + "_train", tr)
        save(name + "_val", va)

    with open(f"{OUT}/eyeball_design_a.txt", "w") as f:
        for split, rows in [("TRAIN", a_tr), ("VAL", a_va)]:
            for c, ln in enumerate(LABELS):
                f.write(f"\n===== {split} / {ln} =====\n")
                r = [x for x in rows if x["label"] == c]
                for x in rng.sample(r, min(15, len(r))):
                    f.write(f"[{x['source']}] {x['text']}\n")
    print("\nSaved to data/. Read data/eyeball_design_a.txt before training.")
