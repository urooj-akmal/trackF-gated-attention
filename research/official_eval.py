"""GSM8K on the authors' released 1B checkpoints (Phase 3.2), 4-shot because they are base models.
   PYTHONPATH=~/tf451 python research/official_eval.py --root ~/ga_models --pkg ~/gapkg
Reports exact-match accuracy and the per-token NLL of the reference solution (more sensitive at low accuracy)."""
import argparse, json, os, re, sys, time
import torch
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--pkg", required=True)
ap.add_argument("--n", type=int, default=1319); ap.add_argument("--shots", type=int, default=4)
args = ap.parse_args()
sys.path.insert(0, os.path.expanduser(args.pkg))

from transformers import AutoTokenizer
from qwen3_gated import configuration_qwen3 as C, modeling_qwen3 as M
dev = "cuda" if torch.cuda.is_available() else "cpu"
gsm = json.load(open('gsm8k.json'))
clean = lambda a: re.sub(r"<<.*?>>", "", a)
head = "".join(f"Question: {q}\nAnswer: {clean(a)}\n\n" for q, a in zip(gsm["train"]["question"][:args.shots], gsm["train"]["answer"][:args.shots]))
os.makedirs("research_results", exist_ok=True)
for name in ["baseline", "gate_headwise", "gate_elementwise"]:
    path = os.path.join(os.path.expanduser(args.root), f"1B_{name}")
    cfg = C.Qwen3Config.from_pretrained(path); cfg._attn_implementation = "eager"
    if not hasattr(cfg, "qkv_bias"): cfg.qkv_bias = False
    tok = AutoTokenizer.from_pretrained(path)
    model, info = M.Qwen3ForCausalLM.from_pretrained(path, config=cfg, torch_dtype=torch.bfloat16, output_loading_info=True)
    assert not info["missing_keys"], info["missing_keys"][:5]
    model = model.to(dev).eval(); per = []; t0 = time.time()
    for i, (q, a) in enumerate(zip(gsm["test"]["question"][:args.n], gsm["test"]["answer"][:args.n])):
        p = tok(head + f"Question: {q}\nAnswer:", return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        c = tok(" " + clean(a), return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        with torch.no_grad():
            ids = torch.cat([p, c], 1)
            lp = torch.log_softmax(model(input_ids=ids, use_cache=False).logits[0, p.size(1) - 1:-1].float(), -1)
            nll = -lp.gather(1, c[0, :, None]).mean().item()
            gen = model.generate(input_ids=p, attention_mask=torch.ones_like(p), max_new_tokens=400, do_sample=False,
                                 stop_strings=["\nQuestion:"], tokenizer=tok, pad_token_id=tok.eos_token_id)[0, p.size(1):]
        text = tok.decode(gen, skip_special_tokens=True).split("Question:")[0]
        m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
        gold = float(a.split("####")[-1].strip().replace(",", ""))
        ok = bool(m) and abs(float(m.group(1).replace(",", "")) - gold) < 1e-6
        per.append({"correct": ok, "nll": nll, "tokens": len(gen), "text": text})
        if (i + 1) % 50 == 0: print(f"{name} {i + 1}/{args.n}  acc {sum(x['correct'] for x in per) / len(per):.3f}", flush=True)
    res = {"name": name, "n": len(per), "shots": args.shots, "accuracy": sum(x["correct"] for x in per) / len(per),
           "nll": sum(x["nll"] for x in per) / len(per), "params": sum(x.numel() for x in model.parameters()),
           "seconds": time.time() - t0, "per_sample": per}
    json.dump(res, open(f"research_results/official_{name}.json", "w"))
    print(name, {k: res[k] for k in ("accuracy", "nll", "params", "seconds")})
    del model; torch.cuda.empty_cache()
