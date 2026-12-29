"""Full GSM8K test set (with reference solutions) and the 40-hardest subset used by your passk.py.
   python research/make_data.py"""
import json, os, re
from datasets import load_dataset
PROMPT = ("Question: {q}\nThink step by step inside <think></think> tags, "
          "then give only the final number inside <answer></answer> tags.\n")
d = load_dataset("openai/gsm8k", "main")["test"]
rows = []
for q, a in zip(d["question"], d["answer"]):
    sol, gold = a.split("####"); gold = gold.strip().replace(",", "")
    sol = re.sub(r"<<.*?>>", "", sol).strip()
    rows.append({"question": q, "prompt": PROMPT.format(q=q), "gold": gold,
                 "completion": f"<think>\n{sol}\n</think>\n<answer>{gold}</answer>",
                 "steps": len([l for l in sol.split("\n") if l.strip()])})
os.makedirs("data/research", exist_ok=True)
hard = sorted(range(len(rows)), key=lambda i: (-rows[i]["steps"], i))[:40]
for name, sel in [("gsm8k_test", rows), ("hard40", [rows[i] for i in hard])]:
    with open(f"data/research/{name}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in sel)
    print(name, len(sel))
