"""Build the Phase 2 dataset: verified DeepSeek-R1 traces in <think>...</think><answer>N</answer> format.
   python phase2/build_data.py"""
import sys, re, json, random, os
sys.path.insert(0, ".")
from collections import Counter
import numpy as np
from datasets import load_dataset
from phase2.common import PROMPT

N_TRAIN, N_VAL, N_EVAL = 600, 40, 150
MIN_THINK, MAX_THINK = 30, 450          # words inside <think>; keeps sequences under about 1000 tokens
SEED = 0
os.makedirs("data/phase2", exist_ok=True)

def norm_q(q): return re.sub(r"\s+", " ", q.lower()).strip()

def to_num(s):
    s = s.replace("\\$", "").replace("$", "").replace(",", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s).replace("\\!", "").strip()
    m = re.fullmatch(r"-?\d+(?:\.\d+)?", s)
    return float(s) if m else None

def final_answer(tail):
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", tail)
    if boxed:
        v = to_num(boxed[-1])
        if v is not None: return v
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", tail)
    return to_num(nums[-1]) if nums else None

gsm = load_dataset("openai/gsm8k", "main")
gold_tr = {norm_q(q): to_num(a.split("####")[-1].strip()) for q, a in zip(gsm["train"]["question"], gsm["train"]["answer"])}
test_q = {norm_q(q) for q in gsm["test"]["question"]}

d = load_dataset("LazyAGI/GSM8K_Deepseek_R1_Distill-Data-7148", split="train")
why, kept, seen = Counter(), [], set()
for q, out in zip(d["instruction"], d["output"]):
    k = norm_q(q)
    if k in seen: why["duplicate question"] += 1; continue
    seen.add(k)
    if k in test_q: why["is a GSM8K test question"] += 1; continue
    if k not in gold_tr: why["question not in GSM8K train (cannot verify)"] += 1; continue
    m = re.search(r"<think>(.*?)</think>(.*)", out, re.S)
    if not m: why["no <think>...</think> block"] += 1; continue
    think, tail = m.group(1).strip(), m.group(2).strip()
    nw = len(think.split())
    if nw < MIN_THINK or nw > MAX_THINK: why["think length out of range"] += 1; continue
    ans = final_answer(tail)
    if ans is None: why["no final answer found"] += 1; continue
    if abs(ans - gold_tr[k]) > 1e-6: why["final answer != GSM8K gold"] += 1; continue
    n = gold_tr[k]; ntxt = str(int(n)) if float(n).is_integer() else str(n)
    kept.append({"question": q.strip(), "prompt": PROMPT.format(q=q.strip()),
                 "completion": f"<think>\n{think}\n</think>\n<answer>{ntxt}</answer>", "gold": ntxt, "think_words": nw})

print(f"source rows: {len(d)}   verified and kept: {len(kept)}")
for r, c in why.most_common(): print(f"  dropped {c:5d}  {r}")
if len(kept) < N_TRAIN + N_VAL:
    print(f"WARNING: only {len(kept)} rows; need {N_TRAIN + N_VAL}. Adjust MAX_THINK or tell me."); 
random.Random(SEED).shuffle(kept)
val, train = kept[:N_VAL], kept[N_VAL:N_VAL + N_TRAIN]
tw = [r["think_words"] for r in train]
print(f"train {len(train)}  val {len(val)}   think words: median {int(np.median(tw))}  p90 {int(np.percentile(tw, 90))}  max {max(tw)}")

test = list(zip(gsm["test"]["question"], gsm["test"]["answer"]))
random.Random(SEED).shuffle(test)
ev = [{"question": q, "prompt": PROMPT.format(q=q), "gold": str(int(to_num(a.split('####')[-1].strip())))} for q, a in test[:N_EVAL]]

def save(name, rows):
    with open(f"data/phase2/{name}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
save("train", train); save("val", val); save("eval", ev)
print("\nSAMPLE TRAINING EXAMPLE\n" + train[0]["prompt"] + train[0]["completion"][:700] + " ...")
print("\nsaved data/phase2/{train,val,eval}.jsonl")
