import torch
from common.attention import EncoderClassifier

model = EncoderClassifier(vocab_size=100, n_classes=3).eval()
ids = torch.randint(1, 100, (4, 10))
ids[0, 6:] = 0   # sentence 0 is padded after 6 tokens
print("logits shape:", tuple(model(ids).shape))

# Padding must not change the answer: same 6 tokens, different amounts of padding
a = torch.randint(1, 100, (1, 6))
short = a
long = torch.cat([a, torch.zeros(1, 4, dtype=torch.long)], dim=1)
print("pad-invariant:", torch.allclose(model(short), model(long), atol=1e-5))
print("params:", sum(p.numel() for p in model.parameters()))
