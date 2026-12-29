"""Evaluate one run (or the base model) on accuracy, repetition, long input and sink statistics.
   python research/evaluate.py --run research_runs/full_headwise_s0
   python research/evaluate.py --name base
   ... --context_tokens 4000    # unrelated problems are placed before the question
   ... --sinks_only"""
import argparse, json, math, os, random, re, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gated_retrofit import attach_gates, sink_stats

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
ap.add_argument("--run", default="")
ap.add_argument("--name", default="")
ap.add_argument("--data", default="data/phase2/eval.jsonl")
ap.add_argument("--n", type=int, default=150)
ap.add_argument("--bsz", type=int, default=16)
ap.add_argument("--max_new", type=int, default=1200)
ap.add_argument("--context_tokens", type=int, default=0)
ap.add_argument("--sink_lengths", default="512,1024,2048")
ap.add_argument("--sink_texts", type=int, default=20)
ap.add_argument("--sinks_only", action="store_true")
ap.add_argument("--samples", type=int, default=0, help="pass@k mode: sample this many answers per problem")
ap.add_argument("--out_dir", default="research_results")
args = ap.parse_args()
name = args.name or os.path.basename(args.run.rstrip("/")) or "base"
dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if dev == "cuda" else torch.float32
tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
if tok.pad_token is None: tok.pad_token = tok.eos_token

def load(attn):
    m = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, attn_implementation=attn)
    if args.run:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, args.run).merge_and_unload()      # merge BEFORE attaching gates
    m.to(dev).eval(); gates = None
    path = os.path.join(args.run, "gates.pt") if args.run else ""
    if path and os.path.exists(path):
        ck = torch.load(path, map_location=dev)
        gates = attach_gates(m, ck["mode"], ck["form"], ck["init_bias"])
        gates.load_state_dict(ck["state"])
    return m, gates

rows = [json.loads(l) for l in open(args.data)]
ev = rows[:args.n]

def with_context(i):
    if not args.context_tokens: return ev[i]["prompt"]
    pool = [r for r in rows if r["question"] != ev[i]["question"]]
    random.Random(i).shuffle(pool)                                         # same distractors for every arm
    parts, used = [], 0
    while used < args.context_tokens:
        q = pool[len(parts) % len(pool)]["question"]
        parts.append("Unrelated problem (ignore): " + q + "\n")
        used += len(tok(parts[-1], add_special_tokens=False).input_ids)
    return "".join(parts) + ev[i]["prompt"]

def num(s):
    s = (s or "").replace("$", "").replace(",", "").replace("%", "").strip()
    return float(s) if re.fullmatch(r"-?\d+(?:\.\d+)?", s) else None
def same(a, b): return a is not None and b is not None and abs(a - b) < 1e-6
def rep4(ids):
    g = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    return 1 - len(set(g)) / len(g) if g else 0.0

result = {"name": name, "args": vars(args)}
def encode_batch(texts):
    e = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    return {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"]}

@torch.no_grad()
def gold_nll(m, i):                                        # mean NLL per token of the reference solution
    p = tok(with_context(i), add_special_tokens=False).input_ids
    c = tok(ev[i]["completion"], add_special_tokens=False).input_ids
    ids = torch.tensor([p + c], device=dev)
    lp = torch.log_softmax(m(ids, use_cache=False).logits[0, len(p) - 1:-1].float(), -1)
    return -lp.gather(1, ids[0, len(p):, None]).mean().item()

def solve_rate(n, c, k):                                   # unbiased pass@k from c correct out of n samples
    return 1 - math.comb(n - c, k) / math.comb(n, k)

if args.samples:
    model, _ = load("sdpa"); per = []
    for i in range(len(ev)):
        torch.manual_seed(100003 + i)                      # same seed per problem for every arm
        enc = encode_batch([with_context(i)])
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=True, temperature=0.7, top_p=0.95, max_new_tokens=args.max_new,
                                 num_return_sequences=args.samples, stop_strings=["</answer>"], tokenizer=tok,
                                 pad_token_id=tok.pad_token_id)[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True); gold = num(ev[i]["gold"])
        cs = cl = 0
        for t in texts:
            m = re.search(r"<answer>\s*([^<]*?)\s*</answer>", t)
            nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", t)
            cs += same(num(m.group(1)) if m else None, gold)
            cl += same(num(nums[-1]) if nums else None, gold)
        per.append({"strict": cs, "lenient": cl, "tokens": float((gen != tok.pad_token_id).sum()) / args.samples})
        print(f"{name}: {i + 1}/{len(ev)}", flush=True)
    ks = [k for k in (1, 4, 16, 64) if k <= args.samples]
    result["passk"] = {key: {k: sum(solve_rate(args.samples, p[key], k) for p in per) / len(per) for k in ks}
                       for key in ("strict", "lenient")}
    result["per_sample"] = per
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(result, open(f"{args.out_dir}/{name}_passk.json", "w")); print(result["passk"]); sys.exit()
if not args.sinks_only:
    model, _ = load("sdpa")
    per = []; t0 = time.time()
    for s in range(0, len(ev), args.bsz):
        idx = range(s, min(s + args.bsz, len(ev)))
        enc = encode_batch([with_context(i) for i in idx])
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, stop_strings=["</answer>"],
                                 tokenizer=tok, pad_token_id=tok.pad_token_id)[:, enc["input_ids"].shape[1]:]
        for i, row in zip(idx, gen):
            ids = [t for t in row.tolist() if t != tok.pad_token_id]
            text = tok.decode(ids, skip_special_tokens=True); gold = num(ev[i]["gold"])
            m = re.search(r"<answer>\s*([^<]*?)\s*</answer>", text)
            nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
            per.append({"strict": same(num(m.group(1)) if m else None, gold),
                        "lenient": same(num(nums[-1]) if nums else None, gold),
                        "format": bool(re.search(r"<think>.*?</think>\s*<answer>.*?</answer>", text, re.S)),
                        "truncated": "</answer>" not in text, "tokens": len(ids), "rep4": rep4(ids), "text": text})
        print(f"{name}: {len(per)}/{len(ev)}", flush=True)
    keys = ["strict", "lenient", "format", "truncated", "tokens", "rep4"]
    result["generate_seconds"] = time.time() - t0
    result["tokens_per_second"] = sum(p["tokens"] for p in per) / result["generate_seconds"]
    if all("completion" in r for r in ev):
        for i, p in enumerate(per): p["nll"] = gold_nll(model, i)
        keys.append("nll")
    result["per_sample"] = per
    for k in keys:
        result[k] = sum(p[k] for p in per) / len(per)
    del model

model, gates = load("eager")
corpus = tok("\n".join(r["prompt"] + r.get("completion", "") for r in rows), add_special_tokens=False).input_ids
result["sinks"] = {}
for L in [int(x) for x in args.sink_lengths.split(",")]:
    windows = [corpus[i * L:(i + 1) * L] for i in range(args.sink_texts)]
    windows = [w for w in windows if len(w) == L]                           # identical windows for every arm
    if not windows: continue
    raws, effs = zip(*[sink_stats(model, gates, torch.tensor([w], device=dev)) for w in windows])
    raw, eff = torch.stack(raws).mean(0), torch.stack(effs).mean(0)
    result["sinks"][str(L)] = {"raw_mean": raw.mean().item(), "effective_mean": eff.mean().item(),
                               "heads_raw_above_half": (raw > 0.5).float().mean().item(),
                               "raw": raw.tolist(), "effective": eff.tolist(), "windows": len(windows)}
os.makedirs(args.out_dir, exist_ok=True)
tag = name + (f"_ctx{args.context_tokens}" if args.context_tokens else "") + ("_sinks" if args.sinks_only else "")
json.dump(result, open(f"{args.out_dir}/{tag}.json", "w"))
print(json.dumps({k: v for k, v in result.items() if k in ("strict", "lenient", "format", "truncated", "tokens", "rep4", "nll", "tokens_per_second")}))
print({L: (round(v["raw_mean"], 3), round(v["effective_mean"], 3)) for L, v in result["sinks"].items()})
