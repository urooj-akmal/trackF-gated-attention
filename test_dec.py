import torch
from common.attention import DecoderLM
m = DecoderLM(vocab_size=50).eval()
ids = torch.randint(1, 50, (2, 12))
out = m(ids)
print("logits:", tuple(out.shape))
ids2 = ids.clone(); ids2[:, -1] = (ids2[:, -1] % 49) + 1
out2 = m(ids2)
print("earlier positions unchanged:", torch.allclose(out[:, :-1], out2[:, :-1], atol=1e-5))
print("last position changed:", not torch.allclose(out[:, -1], out2[:, -1]))
