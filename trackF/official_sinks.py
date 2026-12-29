"""Reproduce the paper's central claim with the authors' released 1B checkpoints: first-token attention sink mass
for baseline vs headwise-gated vs elementwise-gated models (same metric as the small-decoder and Qwen2.5 studies).
   PYTHONPATH=~/tf451 python trackF/official_sinks.py --root ~/ga_models --pkg ~/gapkg
--root holds the folders 1B_baseline, 1B_gate_headwise, 1B_gate_elementwise; --pkg holds the folder qwen3_gated/ (the official repo)."""
import sys, os, json, argparse
import numpy as np
import torch
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--pkg", required=True)
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--max_len", type=int, default=1100)
args = ap.parse_args()
sys.path.insert(0, os.path.expanduser(args.pkg))
import transformers
from transformers import AutoTokenizer
from qwen3_gated import configuration_qwen3 as C, modeling_qwen3 as M
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
print("transformers", transformers.__version__, "(the official code needs 4.51.x)")
dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if dev == "cuda" else torch.float32
os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
texts = []
for l in open("data/phase2/val.jsonl"):
    r = json.loads(l); texts.append(r["prompt"] + r["completion"])
texts = texts[:args.n]

@torch.no_grad()
def measure(model, tok, L, H):
    sink = torch.zeros(L, H); uni = 0.0; nq = 0
    for t in texts:
        ids = tok(t, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=args.max_len).input_ids.to(dev)
        T = ids.size(1)
        att = model(input_ids=ids, output_attentions=True).attentions
        for l, w in enumerate(att):
            sink[l] += w[0, :, 1:, 0].float().sum(-1).cpu()
        uni += sum(1.0 / (q + 1) for q in range(1, T)); nq += T - 1
    return (sink / nq).numpy(), uni / nq

out = {}
for name in ["baseline", "gate_headwise", "gate_elementwise"]:
    path = os.path.join(os.path.expanduser(args.root), f"1B_{name}")
    if not os.path.isdir(path): print("missing", path); continue
    cfg = C.Qwen3Config.from_pretrained(path)
    cfg._attn_implementation = "eager"
    if not hasattr(cfg, "qkv_bias"): cfg.qkv_bias = False
    print(f"{name}: headwise gate={cfg.headwise_attn_output_gate}  elementwise gate={cfg.elementwise_attn_output_gate}  "
          f"layers={cfg.num_hidden_layers} heads={cfg.num_attention_heads}")
    tok = AutoTokenizer.from_pretrained(path)
    model = M.Qwen3ForCausalLM.from_pretrained(path, config=cfg, torch_dtype=dtype).to(dev).eval()
    s, u = measure(model, tok, cfg.num_hidden_layers, cfg.num_attention_heads)
    del model; torch.cuda.empty_cache()
    out[name] = {"sink_mass": s.tolist(), "uniform_baseline": u, "mean": float(s.mean()), "max_head": float(s.max()),
                 "frac_heads_above_0.5": float((s > 0.5).mean()), "frac_heads_above_0.3": float((s > 0.3).mean()),
                 "per_layer_mean": s.mean(1).tolist()}
    print(f"  mean sink {s.mean():.3f}  max head {s.max():.3f}  heads>0.5: {(s > 0.5).mean():.2f}  heads>0.3: {(s > 0.3).mean():.2f}  uniform baseline {u:.3f}")
    print("  per-layer mean:", " ".join(f"{x:.2f}" for x in s.mean(1)), flush=True)
json.dump(out, open("results/official_sinks.json", "w"))
fig, axes = plt.subplots(1, len(out), figsize=(4.8 * len(out), 4.2), squeeze=False)
for ax, (name, d) in zip(axes[0], out.items()):
    im = ax.imshow(np.array(d["sink_mass"]), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_title(name); ax.set_xlabel("head"); ax.set_ylabel("layer")
fig.colorbar(im, ax=axes[0].tolist(), label="attention on first token")
plt.savefig("figures/official_sink_heatmaps.png", dpi=160, bbox_inches="tight")
print("saved figures/official_sink_heatmaps.png and results/official_sinks.json")
