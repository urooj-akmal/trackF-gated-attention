"""Summarize the three matched GPT runs: table, sink-emergence curves and heatmaps.
   python trackF/gpt_summary.py"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
names = [g for g in ["none", "headwise", "elementwise"] if os.path.exists(f"results/gpt_{g}.json")]
R = {g: json.load(open(f"results/gpt_{g}.json")) for g in names}
print(f"{'gate':12s}{'params':>12s}{'val loss':>10s}{'ppl':>8s}{'mean sink':>11s}{'x uniform':>11s}{'max head':>10s}{'heads>0.5':>11s}{'minutes':>9s}")
for g, r in R.items():
    print(f"{g:12s}{r['params']:>12,}{r['final_val_loss']:>10.3f}{r['final_ppl']:>8.1f}{r['mean_sink']:>11.3f}{r['mean_sink'] / r['uniform']:>11.1f}"
          f"{r['max_head']:>10.3f}{r['frac_heads_above_0.5']:>11.2f}{r['minutes']:>9.0f}")
print("uniform-attention reference:", {g: round(r["uniform"], 4) for g, r in R.items()})
col = {"none": "#E36414", "headwise": "#0F4C5C", "elementwise": "#8FB8C0"}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for g, r in R.items():
    ax[0].plot(r["step"], r["sink_mean"], label=g, color=col[g]); ax[1].plot(r["step"], r["val_loss"], label=g, color=col[g])
ax[0].set_xlabel("training step"); ax[0].set_ylabel("mean first-token attention"); ax[0].set_title("Sink emergence"); ax[0].legend()
ax[1].set_xlabel("training step"); ax[1].set_ylabel("validation loss"); ax[1].set_title("Validation loss"); ax[1].legend()
plt.tight_layout(); os.makedirs("figures", exist_ok=True); plt.savefig("figures/gpt_sink_emergence.png", dpi=160)
fig, axes = plt.subplots(1, len(R), figsize=(4.2 * len(R), 3.4), squeeze=False)
for a, (g, r) in zip(axes[0], R.items()):
    im = a.imshow(np.array(r["sink_matrix"]), vmin=0, vmax=1, cmap="viridis", aspect="auto"); a.set_title(f"{g} gate"); a.set_xlabel("head"); a.set_ylabel("layer")
fig.colorbar(im, ax=axes[0].tolist(), label="attention on first token")
plt.savefig("figures/gpt_sink_heatmaps.png", dpi=160, bbox_inches="tight")
print("saved figures/gpt_sink_emergence.png and figures/gpt_sink_heatmaps.png")
