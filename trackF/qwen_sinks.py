"""First-token attention sink mass in a pretrained LLM, base vs LoRA-adapted (Track F evidence).
   python trackF/qwen_sinks.py                                   # base model only
   python trackF/qwen_sinks.py --adapter outputs/lora_r16        # also the adapted model
Sink mass of a head = mean attention that query positions t>=1 put on token 0 (same definition as for the small decoders)."""
import sys, os, json, argparse
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
ap.add_argument("--adapter", default="")
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--max_len", type=int, default=1100)
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if dev == "cuda" else torch.float32
os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)

tok = AutoTokenizer.from_pretrained(args.model)
texts = []
for l in open("data/phase2/val.jsonl"):
    r = json.loads(l); texts.append(r["prompt"] + r["completion"])
texts = texts[:args.n]

def load(adapter):
    try:
        m = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, attn_implementation="eager")
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, attn_implementation="eager")
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    return m.to(dev).eval()

@torch.no_grad()
def measure(model):
    L = model.config.num_hidden_layers; H = model.config.num_attention_heads
    sink = torch.zeros(L, H); uni = 0.0; nq = 0
    for t in texts:
        ids = tok(t, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=args.max_len).input_ids.to(dev)
        T = ids.size(1)
        att = model(ids, output_attentions=True).attentions            # L x (1, H, T, T)
        for l, w in enumerate(att):
            sink[l] += w[0, :, 1:, 0].float().sum(-1).cpu()             # sum over query positions 1..T-1
        uni += sum(1.0 / (q + 1) for q in range(1, T)); nq += T - 1
    return (sink / nq).numpy(), uni / nq

out = {}; runs = [("base", "")] + ([("lora", args.adapter)] if args.adapter else [])
for name, ad in runs:
    m = load(ad); s, u = measure(m); del m; torch.cuda.empty_cache()
    out[name] = {"sink_mass": s.tolist(), "uniform_baseline": u, "mean": float(s.mean()), "max_head": float(s.max()),
                 "frac_heads_above_0.5": float((s > 0.5).mean()), "frac_heads_above_0.3": float((s > 0.3).mean()),
                 "per_layer_mean": s.mean(1).tolist()}
    print(f"{name:5s} mean sink {s.mean():.3f}  max head {s.max():.3f}  heads>0.5: {(s > 0.5).mean():.2f}  heads>0.3: {(s > 0.3).mean():.2f}"
          f"   uniform baseline {u:.3f}")
    print("      per-layer mean:", " ".join(f"{x:.2f}" for x in s.mean(1)))
json.dump(out, open("results/qwen_sinks.json", "w"))
fig, axes = plt.subplots(1, len(out), figsize=(4.8 * len(out), 4.2), squeeze=False)
for ax, (name, d) in zip(axes[0], out.items()):
    im = ax.imshow(np.array(d["sink_mass"]), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_title(f"Qwen {name}"); ax.set_xlabel("head"); ax.set_ylabel("layer")
fig.colorbar(im, ax=axes[0].tolist(), label="attention on first token")
plt.savefig("figures/qwen_sink_heatmaps.png", dpi=160, bbox_inches="tight")
print("saved figures/qwen_sink_heatmaps.png and results/qwen_sinks.json")
