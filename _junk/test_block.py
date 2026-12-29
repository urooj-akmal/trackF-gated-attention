import torch
from common.attention import TransformerBlock, causal_mask

x = torch.randn(2, 5, 128)
for gate in ["none", "headwise", "elementwise"]:
    blk = TransformerBlock(128, 4, 512, gate_type=gate).eval()
    out, w = blk(x, causal_mask(5))
    n = sum(p.numel() for p in blk.parameters())
    print(gate, tuple(out.shape), tuple(w.shape), "params:", n)
