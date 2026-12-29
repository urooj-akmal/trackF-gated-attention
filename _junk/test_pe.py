import torch
from common.attention import PositionalEncoding

pe = PositionalEncoding(128, 64)
x = torch.zeros(1, 10, 128)
out = pe(x)
print("shape:", tuple(out.shape))
print("pos 0, first 4 dims:", out[0, 0, :4])
print("pos 1, first 4 dims:", out[0, 1, :4])
print("pos 0 == pos 1:", torch.equal(out[0, 0], out[0, 1]))
print("params:", sum(p.numel() for p in pe.parameters()))
