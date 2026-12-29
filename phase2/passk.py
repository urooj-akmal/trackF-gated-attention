"""Bonus 2: sample n answers per problem on a fixed set of hard GSM8K test problems; save extracted answers.
   python phase2/passk.py --name base
   python phase2/passk.py --name lora --adapter outputs/lora_r16
Hard = the GSM8K test problems whose reference solutions have the most steps (fixed, independent of either model).
Resumable: finished problems are kept in results/passk_<name>.json."""
import sys, os, re, json, time, argparse
sys.path.insert(0, ".")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from phase2.common import PROMPT

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B"); ap.add_argument("--adapter", default=""); ap.add_argument("--name", required=True)
ap.add_argument("--problems", type=int, default=40); ap.add_argument("--n", type=int, default=64); ap.add_argument("--chunk", type=int, default=64)
ap.add_argument("--max_new", type=int, default=1000); ap.add_argument("--temp", type=float, default=0.7); ap.add_argument("--top_p", type=float, default=0.95)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"; dtype = torch.bfloat16 if dev == "cuda" else torch.float32

def to_num(s):
    s = s.replace("$", "").replace(",", "").replace("%", "").strip()
    return float(s) if re.fullmatch(r"-?\d+(?:\.\d+)?", s) else None
def last_number(t):
    n = re.findall(r"-?\d[\d,]*(?:\.\d+)?", t); return to_num(n[-1]) if n else None

d = load_dataset("openai/gsm8k", "main")["test"]
steps = [(len([l for l in a.split("####")[0].strip().split("\n") if l.strip()]), i) for i, a in enumerate(d["answer"])]
steps.sort(key=lambda r: (-r[0], r[1])); idx = [i for _, i in steps[:args.problems]]
print(f"{len(idx)} hardest test problems by solution length: {min(s for s, _ in steps[:args.problems])} to {max(s for s, _ in steps[:args.problems])} steps")

tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
if tok.pad_token is None: tok.pad_token = tok.eos_token
try: model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
except TypeError: model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
if args.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
model.to(dev).eval()

path = f"results/passk_{args.name}.json"; os.makedirs("results", exist_ok=True)
out = json.load(open(path)) if os.path.exists(path) else {"args": vars(args), "problems": []}
done = {p["idx"] for p in out["problems"]}; t0 = time.time(); todo = [i for i in idx if i not in done]
for c, i in enumerate(todo):
    q, a = d["question"][i], d["answer"][i]; gold = to_num(a.split("####")[-1].strip())
    enc = tok(PROMPT.format(q=q), return_tensors="pt").to(dev); L = enc.input_ids.shape[1]
    strict, lenient, ntok, left = [], [], [], args.n
    torch.manual_seed(args.seed * 100003 + i)
    while left > 0:
        k = min(args.chunk, left); left -= k
        with torch.no_grad():
            g = model.generate(**enc, do_sample=True, temperature=args.temp, top_p=args.top_p, max_new_tokens=args.max_new,
                               num_return_sequences=k, stop_strings=["</answer>"], tokenizer=tok, pad_token_id=tok.pad_token_id)
        gen = g[:, L:]; texts = tok.batch_decode(gen, skip_special_tokens=True)
        for t, row in zip(texts, gen):
            m = re.search(r"<answer>\s*([^<]*?)\s*</answer>", t)
            strict.append(to_num(m.group(1)) if m else None); lenient.append(last_number(t)); ntok.append(int((row != tok.pad_token_id).sum()))
    out["problems"].append({"idx": i, "gold": gold, "strict": strict, "lenient": lenient, "tokens": ntok})
    json.dump(out, open(path, "w"))
    el = time.time() - t0; print(f"problem {c + 1}/{len(todo)}  strict correct {sum(x == gold for x in strict)}/{args.n}  "
          f"lenient {sum(x == gold for x in lenient)}/{args.n}  avg tokens {sum(ntok) / len(ntok):.0f}  {el / 60:.1f} min, about {el / (c + 1) * (len(todo) - c - 1) / 60:.0f} min left", flush=True)
print("saved", path)
