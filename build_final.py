import os, random
from build_dataset import (load_sources, build_binned, build_balanced, split_groups,
                           report, leaks, save, SEED, OUT)

os.makedirs(OUT, exist_ok=True)
rng = random.Random(SEED)
S = load_sources()

ALL = {0: ["gsm8k", "svamp"], 1: ["stackoverflow", "codealpaca", "mbpp"],
       2: ["folio", "proofwriter", "logiqa_nli"]}
A_TR = {0: ["gsm8k"], 1: ["stackoverflow", "codealpaca"], 2: ["logiqa_nli", "proofwriter"]}
A_VA = {0: ["svamp"], 1: ["mbpp"], 2: ["folio"]}
P = lambda spec: {c: {s: S[s] for s in spec[c]} for c in range(3)}

print()
# Design B: every source split 75/25 by group, then 100 train / 35 val per bin per class
tr_pool = {c: {} for c in range(3)}
va_pool = {c: {} for c in range(3)}
for c in range(3):
    for s in ALL[c]:
        tr_pool[c][s], va_pool[c][s] = split_groups(S[s], 0.75, rng)
b_tr = build_binned(tr_pool, 100, rng, "B train")
b_va = build_binned(va_pool, 35, rng, "B val")

# Design A: train on some sources, validate on sources never seen
a_tr = build_binned(P(A_TR), 100, rng, "A train")
a_va = build_balanced(P(A_VA), 300, rng)

for name, tr, va in [("design_a", a_tr, a_va), ("design_b", b_tr, b_va)]:
    report(name + " train", tr)
    report(name + " val", va)
    t, g = leaks(tr, va)
    print(f"  leaks train/val: exact-text {t}, same-group {g}")
    save(name + "_train", tr)
    save(name + "_val", va)

with open(f"{OUT}/eyeball.txt", "w") as f:
    for name, rows in [("A_TRAIN", a_tr), ("A_VAL", a_va), ("B_TRAIN", b_tr)]:
        for c, ln in enumerate(["math", "code", "logic"]):
            f.write(f"\n===== {name} / {ln} =====\n")
            r = [x for x in rows if x["label"] == c]
            for x in rng.sample(r, min(15, len(r))):
                f.write(f"[{x['source']}] {x['text']}\n")
print("\nSaved to data/. Read data/eyeball.txt before training.")
