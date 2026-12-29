"""Attention-sink diagnostics for the saved refined decoders (Track F evidence).
  python phase1_transformers/sink_diagnostics.py            # all checkpoints in results/decoder_refined/
Per head: sink mass (attention on the first token, <bos>), normalised attention entropy, mean gate value.
Per model: repetition rate of greedy generations (share of repeated 4-grams)."""
import sys, os, json, glob, re, argparse
sys.path.insert(0, ".")
from collections import defaultdict
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.attention import DecoderLM
from phase1_transformers.train_decoder_refined import (
    load_split, make_examples, encode_examples, pack, generate, tokenize, SPECIAL)

ap = argparse.ArgumentParser()
ap.add_argument("--n_eval", type=int, default=200)     # test problems used for the attention statistics
ap.add_argument("--n_gen", type=int, default=50)       # prompts used for the repetition rate
ap.add_argument("--dir", default="results/decoder_refined")
args = ap.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("results/sink", exist_ok=True); os.makedirs("figures", exist_ok=True)

def load_model(path):
    ck = torch.load(path, map_location=device, weights_only=False)
    c = ck["cfg"]
    m = DecoderLM(len(ck["itos"]), d_model=c["d_model"], n_heads=c["heads"], n_layers=c["layers"],
                  d_ff=c["d_ff"], max_len=c["max_len"], dropout=c["dropout"], gate_type=c["gate"],
                  pad_id=c["pad_id"]).to(device)
    m.load_state_dict(ck["state"]); m.eval()
    return m, ck

@torch.no_grad()
def attention_stats(model, examples, L, H):
    sink, ent, gate = torch.zeros(L, H), torch.zeros(L, H), torch.zeros(L, H)
    n_q = n_t = 0
    for s in range(0, len(examples), 32):
        ids, _ = pack(examples[s:s + 32], device)
        keep = ids != SPECIAL["<pad>"]
        _, attns = model(ids, return_attn=True)
        T = ids.size(1)
        qm = keep.clone(); qm[:, 0] = False                         # position 0 can only attend to itself
        qmf = qm[:, None, :].float()                                # (B,1,T)
        norm = torch.log(torch.arange(T, device=device).float() + 1).clamp(min=1e-6)   # entropy of uniform over t+1 keys
        for l, w in enumerate(attns):                               # w: (B,H,T,T)
            sink[l] += (w[..., 0] * qmf).sum((0, 2)).cpu()
            e = -(w * torch.log(w + 1e-9)).sum(-1) / norm           # (B,H,T), 1 = uniform, 0 = one-hot
            ent[l] += (e * qmf).sum((0, 2)).cpu()
            g = getattr(model.blocks[l].self_attn, "last_gate", None)
            if g is not None:
                gate[l] += (g.mean(-1) * keep[:, None, :].float()).sum((0, 2)).cpu()
        n_q += int(qm.sum()); n_t += int(keep.sum())
    return sink / n_q, ent / n_q, gate / n_t

def repetition_rate(model, ck, examples):
    stoi, itos = ck["stoi"], ck["itos"]; c = ck["cfg"]; rates = []
    for ex in examples:
        prompt = ex["raw"].split("\nanswer:", 1)[0] + "\nanswer:"
        pid = [SPECIAL["<bos>"]] + [stoi.get(w, SPECIAL["<unk>"]) for w in tokenize(prompt)]
        gen, _ = generate(model, pid, itos, device, c["max_len"])
        grams = [tuple(gen[i:i + 4]) for i in range(len(gen) - 3)]
        if grams: rates.append(1 - len(set(grams)) / len(grams))
    return float(np.mean(rates)) if rates else float("nan")

raw_test = load_split("test", None)
test_examples, _ = make_examples(raw_test, 256)
paths = sorted(glob.glob(f"{args.dir}/*_seed*.pt"))
print(f"{len(paths)} checkpoints")
rows = defaultdict(list); first_heat = {}
for p in paths:
    name = os.path.basename(p)[:-3]
    model, ck = load_model(p); c = ck["cfg"]
    ex = encode_examples(test_examples, ck["stoi"])
    sink, ent, gate = attention_stats(model, ex[:args.n_eval], c["layers"], c["heads"])
    rep = repetition_rate(model, ck, ex[:args.n_gen])
    rec = {"name": name, "gate": c["gate"], "sink_mass": sink.tolist(), "entropy": ent.tolist(),
           "gate_mean": gate.tolist(), "repetition": rep,
           "mean_sink": sink.mean().item(), "max_head_sink": sink.max().item(),
           "frac_sink_heads": (sink > 0.5).float().mean().item(), "mean_entropy": ent.mean().item()}
    json.dump(rec, open(f"results/sink/{name}.json", "w"))
    rows[c["gate"]].append(rec)
    if "seed0" in name: first_heat[c["gate"]] = sink.numpy()
    print(f"{name:28s} sink {rec['mean_sink']:.3f}  max-head {rec['max_head_sink']:.3f}  "
          f"sink-heads {rec['frac_sink_heads']:.2f}  entropy {rec['mean_entropy']:.3f}  repetition {rep:.3f}", flush=True)

def ms(v): return f"{np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}"
print("\nSUMMARY over seeds (mean ± std)")
print(f"{'gate':12s} {'mean sink':>14s} {'sink-head share':>16s} {'entropy':>14s} {'repetition':>14s}")
for g in ["none", "headwise", "elementwise"]:
    if g in rows:
        r = rows[g]
        print(f"{g:12s} {ms([x['mean_sink'] for x in r]):>14s} {ms([x['frac_sink_heads'] for x in r]):>16s} "
              f"{ms([x['mean_entropy'] for x in r]):>14s} {ms([x['repetition'] for x in r]):>14s}  (n={len(r)})")

if first_heat:
    fig, axes = plt.subplots(1, len(first_heat), figsize=(4.2 * len(first_heat), 3.4), squeeze=False)
    for ax, g in zip(axes[0], [g for g in ["none", "headwise", "elementwise"] if g in first_heat]):
        im = ax.imshow(first_heat[g], vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_title(f"{g} gate (seed 0)"); ax.set_xlabel("head"); ax.set_ylabel("layer")
    fig.colorbar(im, ax=axes[0].tolist(), label="attention on first token")
    plt.savefig("figures/sink_heatmaps.png", dpi=160, bbox_inches="tight")
    print("saved figures/sink_heatmaps.png")
