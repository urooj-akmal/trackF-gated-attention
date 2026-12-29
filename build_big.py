import re, json, random
from collections import Counter
import numpy as np
from datasets import load_dataset
from phase1_transformers.data_decoder import clean_answer, tok

def norm(t):
    return re.sub(r"\s+", " ", t.lower()).strip()

test_q = {norm(q) for q in load_dataset("openai/gsm8k", "main")["test"]["question"]}
print("GSM8K test questions to protect:", len(test_q))

d = load_dataset("meta-math/MetaMathQA")["train"]
print("MetaMathQA rows:", len(d))

kept, why = [], Counter()
for q, resp, typ, oq in zip(d["query"], d["response"], d["type"], d["original_question"]):
    if not typ.startswith("GSM"):
        why["not GSM type"] += 1; continue
    if norm(q) in test_q or norm(oq) in test_q:
        why["matches GSM8K test"] += 1; continue
    if resp.count("####") != 1 or "\\" in resp or "boxed" in resp:
        why["format/LaTeX"] += 1; continue
    steps, tail = resp.split("####")
    final = tail.strip().split("\n")[0].strip().replace(",", "").replace("$", "")
    if not re.fullmatch(r"-?\d+(\.\d+)?", final):
        why["answer not a plain number"] += 1; continue
    steps = re.sub(r"(?<=\d),(?=\d)", "", clean_answer(steps)).strip()
    if len(tok(steps)) + 2 > 256:
        why["longer than 256 tokens"] += 1; continue
    kept.append({"steps": steps, "final": final, "type": typ})

print("kept:", len(kept))
for k, v in why.most_common(): print(f"  dropped {v:7d}  {k}")
print("kept by type:", dict(Counter(r["type"] for r in kept)))
print("median trace tokens:", int(np.median([len(tok(r["steps"])) for r in kept[:5000]])))
random.Random(0).shuffle(kept)
with open("data/big_gsm.jsonl", "w") as f:
    for r in kept: f.write(json.dumps(r) + "\n")
print("saved data/big_gsm.jsonl")
