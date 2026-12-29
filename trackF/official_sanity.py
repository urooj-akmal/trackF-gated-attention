"""Check that the three official checkpoints really loaded as working language models.
   PYTHONPATH=~/tf451 python trackF/official_sanity.py --root ~/ga_models --pkg ~/gapkg"""
import sys, os, json, math, argparse
import torch
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--pkg", required=True); ap.add_argument("--n", type=int, default=20)
args = ap.parse_args()
sys.path.insert(0, os.path.expanduser(args.pkg))
from transformers import AutoTokenizer
from qwen3_gated import configuration_qwen3 as C, modeling_qwen3 as M
dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if dev == "cuda" else torch.float32
texts = [json.loads(l) for l in open("data/phase2/val.jsonl")][:args.n]
texts = [r["prompt"] + r["completion"] for r in texts]
for name in ["baseline", "gate_headwise", "gate_elementwise"]:
    path = os.path.join(os.path.expanduser(args.root), f"1B_{name}")
    cfg = C.Qwen3Config.from_pretrained(path); cfg._attn_implementation = "eager"
    if not hasattr(cfg, "qkv_bias"): cfg.qkv_bias = False
    tok = AutoTokenizer.from_pretrained(path)
    model, info = M.Qwen3ForCausalLM.from_pretrained(path, config=cfg, torch_dtype=dtype, output_loading_info=True)
    model = model.to(dev).eval()
    miss, unexp = info.get("missing_keys", []), info.get("unexpected_keys", [])
    tot = n = 0
    with torch.no_grad():
        for t in texts:
            ids = tok(t, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1100).input_ids.to(dev)
            loss = model(input_ids=ids, labels=ids).loss.item(); tot += loss * (ids.size(1) - 1); n += ids.size(1) - 1
        prompt = tok("Question: Tom has 3 apples and buys 4 more. How many apples does he have?\nAnswer:", return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        gen = model.generate(prompt, max_new_tokens=25, do_sample=False)
    print(f"{name:17s} missing keys: {len(miss):3d}   unexpected keys: {len(unexp):3d}   loss {tot / n:.2f}  perplexity {math.exp(tot / n):.1f}")
    if miss: print("    missing, first 3:", miss[:3])
    print("    sample:", repr(tok.decode(gen[0][prompt.size(1):], skip_special_tokens=True)[:110]))
    del model; torch.cuda.empty_cache()
print("\nA working model has 0 missing keys and perplexity far below the vocabulary size (about 150000 for a random model).")
