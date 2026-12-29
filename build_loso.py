import json, random
from collections import defaultdict

rng = random.Random(0)
rows, seen = [], set()
for d in "ab":
    for sp in ("train", "val"):
        for line in open(f"data/design_{d}_{sp}.jsonl"):
            r = json.loads(line)
            if r["text"] not in seen:
                seen.add(r["text"])
                rows.append(r)
print("pooled unique rows:", len(rows))

pool = defaultdict(list)
for r in rows:
    pool[(r["label"], r["source"])].append(r)
for k in sorted(pool):
    print(" ", k, len(pool[k]))

# class 0 = math, 1 = code, 2 = logic. Each fold holds out one source per class.
FOLDS = {
    "f1": {0: ["svamp"], 1: ["mbpp"],          2: ["folio"]},
    "f2": {0: ["gsm8k"], 1: ["codealpaca"],    2: ["proofwriter"]},
    "f3": {0: ["gsm8k"], 1: ["stackoverflow"], 2: ["logiqa_nli"]},
}
SRC = {0: ["gsm8k", "svamp"], 1: ["stackoverflow", "codealpaca", "mbpp"],
       2: ["folio", "proofwriter", "logiqa_nli"]}

for name, held in FOLDS.items():
    tr_pool, va_pool = {}, {}
    for c in range(3):
        tr_pool[c] = [r for s in SRC[c] if s not in held[c] for r in pool[(c, s)]]
        va_pool[c] = [r for s in held[c] for r in pool[(c, s)]]
    n_tr = min(min(len(tr_pool[c]) for c in range(3)), 3000)
    n_va = min(min(len(va_pool[c]) for c in range(3)), 900)
    tr = [r for c in range(3) for r in rng.sample(tr_pool[c], n_tr)]
    va = [r for c in range(3) for r in rng.sample(va_pool[c], n_va)]
    rng.shuffle(tr); rng.shuffle(va)
    for sp, data in (("train", tr), ("val", va)):
        with open(f"data/design_{name}_{sp}.jsonl", "w") as f:
            for r in data:
                f.write(json.dumps(r) + "\n")
    print(f"{name}: held out {held}  train {len(tr)} ({n_tr}/class)  val {len(va)} ({n_va}/class)")
