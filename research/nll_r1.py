"""Held-out loss on R1-style traces (same format as training) for every trained arm and the base model.
No retraining and no generation.   python research/nll_r1.py          (run from genai_project/)
Uses verified traces that your build_data.py filter keeps but did not put in train (600) or val (40)."""
import argparse, glob, json, os, random, re, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gated_retrofit import attach_gates

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
ap.add_argument("--runs", default="research_runs")
ap.add_argument("--data", default="data/research/r1_heldout.jsonl")
ap.add_argument("--n", type=int, default=500)
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if dev == "cuda" else torch.float32

def build(path):                                            # same filter and shuffle as phase2/build_data.py
    from datasets import load_dataset
    PROMPT = ("Question: {q}\nThink step by step inside <think></think> tags, "
              "then give only the final number inside <answer></answer> tags.\n")
    norm = lambda q: re.sub(r"\s+", " ", q.lower()).strip()
    def num(s):
        s = s.replace("\\$", "").replace("$", "").replace(",", "").replace("\\%", "").replace("%", "")
        s = re.sub(r"\\text\{[^}]*\}", "", s).replace("\\!", "").strip()
        return float(s) if re.fullmatch(r"-?\d+(?:\.\d+)?", s) else None
    def final(tail):
        b = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", tail)
        if b and num(b[-1]) is not None: return num(b[-1])
        n = re.findall(r"-?\d[\d,]*(?:\.\d+)?", tail)
        return num(n[-1]) if n else None
    gsm = load_dataset("openai/gsm8k", "main")
    gold = {norm(q): num(a.split("####")[-1].strip()) for q, a in zip(gsm["train"]["question"], gsm["train"]["answer"])}
    test = {norm(q) for q in gsm["test"]["question"]}
    d = load_dataset("LazyAGI/GSM8K_Deepseek_R1_Distill-Data-7148", split="train")
    kept, seen = [], set()
    for q, out in zip(d["instruction"], d["output"]):
        k = norm(q)
        if k in seen: continue
        seen.add(k)
        m = re.search(r"<think>(.*?)</think>(.*)", out, re.S)
        if k in test or k not in gold or not m: continue
        think, ans = m.group(1).strip(), final(m.group(2).strip())
        if not 30 <= len(think.split()) <= 450 or ans is None or abs(ans - gold[k]) > 1e-6: continue
        g = gold[k]; g = str(int(g)) if float(g).is_integer() else str(g)
        kept.append({"prompt": PROMPT.format(q=q.strip()), "completion": f"<think>\n{think}\n</think>\n<answer>{g}</answer>"})
    random.Random(0).shuffle(kept)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f: f.writelines(json.dumps(r) + "\n" for r in kept[640:])

if not os.path.exists(args.data): build(args.data)
rows = [json.loads(l) for l in open(args.data)][:args.n]
tok = AutoTokenizer.from_pretrained(args.model)

@torch.no_grad()
def score(run):
    m = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    if run:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, run).merge_and_unload()
    m.to(dev).eval()
    if run and os.path.exists(f"{run}/gates.pt"):
        ck = torch.load(f"{run}/gates.pt", map_location=dev)
        attach_gates(m, ck["mode"], ck["form"], ck["init_bias"]).load_state_dict(ck["state"])
    elif run and re.search(r"_(headwise|constant)_s\d+$", run):
        sys.exit(f"{run} is a gated arm but has no gates.pt")
    out = []
    for r in rows:
        p = tok(r["prompt"], add_special_tokens=False).input_ids
        c = tok(r["completion"], add_special_tokens=False).input_ids
        ids = torch.tensor([p + c], device=dev)
        lp = torch.log_softmax(m(ids, use_cache=False).logits[0, len(p) - 1:-1].float(), -1)
        out.append(-lp.gather(1, ids[0, len(p):, None]).mean().item())
    return out

res = {"base": score("")}
print(f"{len(rows)} held-out traces\nbase            {sum(res['base']) / len(rows):.4f}")
for run in sorted(glob.glob(f"{args.runs}/*_s[0-9]")):
    name = os.path.basename(run); res[name] = score(run)
    print(f"{name:15s} {sum(res[name]) / len(rows):.4f}", flush=True)
os.makedirs("research_results", exist_ok=True)
json.dump(res, open("research_results/nll_r1.json", "w"))
rng = random.Random(0)
print("\npaired difference (negative = first is better), 95% bootstrap over traces")
for a, b in [("full_headwise", "full_off"), ("noqk_headwise", "noqk_off"), ("full_headwise", "full_constant")]:
    for s in range(3):
        x, y = f"{a}_s{s}", f"{b}_s{s}"
        if x in res and y in res:
            d = [i - j for i, j in zip(res[x], res[y])]
            ms = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000))
            print(f"  {x} - {y}: {sum(d) / len(d):+.4f} [{ms[50]:+.4f}, {ms[1949]:+.4f}]")
