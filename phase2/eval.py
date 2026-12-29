"""Base vs LoRA-adapted evaluation on 150 held-out GSM8K test problems (Phase 2.3).
   python phase2/eval.py --name base
   python phase2/eval.py --name lora --adapter outputs/lora_r16"""
import sys, os, re, json, math, argparse
sys.path.insert(0, ".")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
ap.add_argument("--adapter", default="")
ap.add_argument("--name", required=True)
ap.add_argument("--n", type=int, default=150)
ap.add_argument("--bsz", type=int, default=16)
ap.add_argument("--max_new", type=int, default=800)
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if dev == "cuda" else torch.float32

tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
if tok.pad_token is None: tok.pad_token = tok.eos_token
try:
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
except TypeError:
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
if args.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
model.to(dev).eval()

rows = [json.loads(l) for l in open("data/phase2/eval.jsonl")][:args.n]

def to_num(s):
    s = s.replace("$", "").replace(",", "").replace("%", "").strip()
    return float(s) if re.fullmatch(r"-?\d+(?:\.\d+)?", s) else None
def same(a, b): return a is not None and b is not None and abs(a - b) < 1e-6
def last_number(t):
    n = re.findall(r"-?\d[\d,]*(?:\.\d+)?", t)
    return to_num(n[-1]) if n else None
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)

texts = []
for i in range(0, len(rows), args.bsz):
    b = rows[i:i + args.bsz]
    enc = tok([r["prompt"] for r in b], return_tensors="pt", padding=True).to(dev)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, stop_strings=["</answer>"],
                             tokenizer=tok, pad_token_id=tok.pad_token_id)
    texts += tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    print(f"  generated {len(texts)}/{len(rows)}", flush=True)

res = []
for r, t in zip(rows, texts):
    gold = to_num(r["gold"])
    m = re.search(r"<answer>\s*([^<]*?)\s*</answer>", t)
    strict = same(to_num(m.group(1)) if m else None, gold)
    lenient = same(last_number(t), gold)
    fmt = bool(re.search(r"<think>.*?</think>\s*<answer>.*?</answer>", t, re.S))
    th = re.search(r"<think>(.*?)</think>", t, re.S)
    res.append({"strict": strict, "lenient": lenient, "format": fmt,
                "think_tokens": len(tok(th.group(1) if th else t, add_special_tokens=False).input_ids),
                "total_tokens": len(tok(t, add_special_tokens=False).input_ids),
                "truncated": "</answer>" not in t})
n = len(res); avg = lambda k: sum(x[k] for x in res) / n
s_lo, s_hi = wilson(sum(x["strict"] for x in res), n)
print(f"\n=== {args.name}  (n={n}, greedy, max_new_tokens={args.max_new})")
print(f"accuracy, strict <answer> tag : {avg('strict'):.3f}   95% CI [{s_lo:.3f}, {s_hi:.3f}]")
print(f"accuracy, last number in text : {avg('lenient'):.3f}")
print(f"format compliance             : {avg('format'):.3f}")
print(f"avg reasoning tokens          : {avg('think_tokens'):.0f}   (whole output if no <think> block)")
print(f"avg total generated tokens    : {avg('total_tokens'):.0f}")
print(f"never closed </answer>        : {avg('truncated'):.3f}")
os.makedirs("results", exist_ok=True)
json.dump({"name": args.name, "adapter": args.adapter, "n": n, "strict": avg("strict"), "strict_ci": [s_lo, s_hi],
           "lenient": avg("lenient"), "format": avg("format"), "think_tokens": avg("think_tokens"),
           "total_tokens": avg("total_tokens"), "truncated": avg("truncated"),
           "per_sample": res, "samples": [{"gold": r["gold"], "text": t} for r, t in zip(rows[:20], texts[:20])]},
          open(f"results/phase2_{args.name}.json", "w"))
