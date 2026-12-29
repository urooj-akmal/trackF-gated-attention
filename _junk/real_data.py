import json, os, re, random
from collections import Counter
import numpy as np
from datasets import load_dataset

SEED = 0
MIN_W, MAX_W = 8, 80
LABELS = ["math", "code", "logic"]
N_TRAIN, N_VAL = 900, 300
OUT = "data"

CLASS_SRC = {0: ["gsm8k", "svamp"], 1: ["codealpaca", "mbpp"], 2: ["folio", "proofwriter", "logiqa_nli"]}
TRAIN_SRC = {0: ["gsm8k"], 1: ["codealpaca"], 2: ["folio", "proofwriter"]}
VAL_SRC = {0: ["svamp"], 1: ["mbpp"], 2: ["logiqa_nli"]}


def clean(t):
    for a, b in [("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"')]:
        t = t.replace(a, b)
    return re.sub(r"\s+", " ", t).strip()


def ok(t):
    if "http" in t or "](" in t:
        return False
    if not (MIN_W <= len(t.split()) <= MAX_W):
        return False
    chars = [c for c in t if not c.isspace()]
    return len(chars) > 0 and sum(c.isalpha() for c in chars) / len(chars) >= 0.6


def collect(source, label, items):
    seen_g, seen_t, kept, raw = set(), set(), [], 0
    for text, group in items:
        raw += 1
        text = clean(text)
        key = text.lower()
        if group in seen_g or key in seen_t or not ok(text):
            continue
        seen_g.add(group)
        seen_t.add(key)
        kept.append({"text": text, "source": source, "label": label})
    print(f"{source:12s} raw {raw:6d}   kept {len(kept):6d}")
    return kept


def load_sources():
    S = {}
    g = load_dataset("openai/gsm8k", "main")["train"]
    S["gsm8k"] = collect("gsm8k", 0, ((q, i) for i, q in enumerate(g["question"])))

    sv = load_dataset("ChilleD/SVAMP")
    items, i = [], 0
    for split in sv:
        for b, q in zip(sv[split]["Body"], sv[split]["Question"]):
            items.append((b.strip().rstrip(".") + ". " + q, i))
            i += 1
    S["svamp"] = collect("svamp", 0, items)

    ca = load_dataset("sahil2801/CodeAlpaca-20k")["train"]
    S["codealpaca"] = collect("codealpaca", 1, (
        (ins, i) for i, (ins, inp) in enumerate(zip(ca["instruction"], ca["input"])) if not inp.strip()))

    mb = load_dataset("google-research-datasets/mbpp", "full")
    items = [(t, tid) for split in mb for t, tid in zip(mb[split]["text"], mb[split]["task_id"])]
    S["mbpp"] = collect("mbpp", 1, items)

    f = load_dataset("tasksource/folio")["train"]
    S["folio"] = collect("folio", 2, (
        (p.replace("\n", " ") + " " + c, sid) for p, c, sid in zip(f["premises"], f["conclusion"], f["story_id"])))

    p = load_dataset("tasksource/proofwriter", split="train").shuffle(seed=SEED).select(range(30000))
    S["proofwriter"] = collect("proofwriter", 2, ((t + " " + q, t) for t, q in zip(p["theory"], p["question"])))

    lq = load_dataset("tasksource/logiqa-2.0-nli")["train"]
    S["logiqa_nli"] = collect("logiqa_nli", 2, ((pr + " " + h, pr) for pr, h in zip(lq["premise"], lq["hypothesis"])))
    random.Random(SEED).shuffle(S['proofwriter'])
    S['proofwriter'] = S['proofwriter'][:300]
    return S


def mix(pools, n, rng):
    # Equal share per source. If a source runs short, its leftover goes to sources with spare rows.
    pools = {s: rng.sample(r, len(r)) for s, r in pools.items()}
    take = {s: 0 for s in pools}
    left = n
    active = [s for s in pools if pools[s]]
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
    out = []
    for s in pools:
        out += pools[s][:take[s]]
    return out


def build_split(pools, n, rng):
    # pools: {class: {source: [rows]}}. All classes are cut to the same size.
    avail = [sum(len(r) for r in pools[c].values()) for c in range(3)]
    n_eff = min(n, *avail)
    out = []
    for c in range(3):
        out += mix(pools[c], n_eff, rng)
    rng.shuffle(out)
    return out


def build_matched(pools, n, rng, width=10):
    # Same number of rows per class inside every word-count bin, so length carries no label signal.
    bins = {}
    for c in range(3):
        for src, rows in pools[c].items():
            for r in rows:
                b = len(r["text"].split()) // width
                bins.setdefault(b, {}).setdefault(c, {}).setdefault(src, []).append(r)
    ks = {}
    for b, per_c in bins.items():
        if len(per_c) < 3:
            continue
        k = min(sum(len(v) for v in per_c[c].values()) for c in range(3))
        if k >= 3:
            ks[b] = k
    total = sum(ks.values())
    scale = min(1.0, n / total) if total else 0
    out = []
    for b, k in ks.items():
        kb = max(1, int(k * scale))
        for c in range(3):
            out += mix(bins[b][c], kb, rng)
    print(f"  matched bins: {sorted(ks)}  rows per class: {sum(max(1, int(k * scale)) for k in ks.values())}")
    rng.shuffle(out)
    return out


def report(name, split, rows):
    print(f"\n[{name}] {split}: {len(rows)} rows")
    for c, lname in enumerate(LABELS):
        r = [x for x in rows if x["label"] == c]
        med = int(np.median([len(x["text"].split()) for x in r]))
        print(f"  {lname:5s} n={len(r):4d}  median_words={med:3d}  sources={dict(Counter(x['source'] for x in r))}")


def length_baseline(train, val):
    b = lambda x: len(x["text"].split()) // 5
    table = {}
    for x in train:
        table.setdefault(b(x), Counter())[x["label"]] += 1
    overall = Counter(x["label"] for x in train).most_common(1)[0][0]
    hit = 0
    for x in val:
        pred = table[b(x)].most_common(1)[0][0] if b(x) in table else overall
        hit += pred == x["label"]
    return hit / len(val)


def overlap(train, val):
    return len({x["text"].lower() for x in train} & {x["text"].lower() for x in val})


def save(name, rows):
    with open(f"{OUT}/{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(SEED)
    S = load_sources()

    # Design A: held-out sources
    a_tr = build_matched({c: {s: S[s] for s in TRAIN_SRC[c]} for c in range(3)}, N_TRAIN, rng)
    a_va = build_split({c: {s: S[s] for s in VAL_SRC[c]} for c in range(3)}, N_VAL, rng)
    a_va_m = build_matched({c: {s: S[s] for s in VAL_SRC[c]} for c in range(3)}, N_VAL, rng)
    save("design_a_val_matched", a_va_m)

    # Design B: every source split 75/25
    b_tr_pool, b_va_pool = {c: {} for c in range(3)}, {c: {} for c in range(3)}
    for c in range(3):
        for s in CLASS_SRC[c]:
            rows = S[s][:]
            rng.shuffle(rows)
            k = int(0.75 * len(rows))
            b_tr_pool[c][s], b_va_pool[c][s] = rows[:k], rows[k:]
    b_tr = build_matched(b_tr_pool, N_TRAIN, rng)
    b_va = build_matched(b_va_pool, N_VAL, rng)

    for name, tr, va in [("design_a", a_tr, a_va), ("design_b", b_tr, b_va)]:
        report(name, "train", tr)
        report(name, "val", va)
        print(f"  exact-text overlap train/val: {overlap(tr, va)}")
        print(f"  length-only baseline accuracy (chance 0.333): {length_baseline(tr, va):.3f}")
        save(name + "_train", tr)
        save(name + "_val", va)

    # Eyeball file: read this yourself before training
    with open(f"{OUT}/eyeball_design_a.txt", "w") as f:
        for split, rows in [("TRAIN", a_tr), ("VAL", a_va)]:
            for c, lname in enumerate(LABELS):
                f.write(f"\n===== {split} / {lname} =====\n")
                r = [x for x in rows if x["label"] == c]
                for x in rng.sample(r, min(15, len(r))):
                    f.write(f"[{x['source']}] {x['text']}\n")
    print("\nSaved to data/. Read data/eyeball_design_a.txt before training.")
