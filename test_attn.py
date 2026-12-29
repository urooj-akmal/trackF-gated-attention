import torch
from common.attention import MultiHeadAttention, causal_mask, padding_mask
from common.utils import set_seed

set_seed(0)
B, T, D, H = 2, 5, 128, 4
x = torch.randn(B, T, D)

for gate in ["none", "headwise", "elementwise"]:
    attn = MultiHeadAttention(D, H, gate_type=gate).eval()
    out, w = attn(x, x, mask=causal_mask(T))
    print(f"[{gate}] out {tuple(out.shape)} weights {tuple(w.shape)}")
    print("  rows sum to 1:", torch.allclose(w.sum(-1), torch.ones(B, H, T), atol=1e-5))
    print("  no peeking (upper triangle = 0):", bool((w.triu(1).abs().sum() == 0)))

    # Causality test: change only the LAST token, earlier outputs must not change
    x2 = x.clone()
    x2[:, -1, :] = torch.randn(B, D)
    out2, _ = attn(x2, x2, mask=causal_mask(T))
    print("  earlier positions unchanged:", torch.allclose(out[:, :-1], out2[:, :-1], atol=1e-6))
    print("  last position changed:", not torch.allclose(out[:, -1], out2[:, -1]))

# Padding test: last 2 tokens of sentence 0 are padding
keep = torch.ones(B, T, dtype=torch.bool)
keep[0, 3:] = False
attn = MultiHeadAttention(D, H).eval()
_, w = attn(x, x, mask=padding_mask(keep))
print("attention on pad tokens (should be 0):", w[0, :, :, 3:].abs().sum().item())
