import sys
sys.path.insert(0, ".")
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.utils import set_seed
from common.attention import EncoderClassifier
from phase1_transformers.data import build, build_vocab, encode, LABELS

set_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LEN = 32

train_data = build(300, seed=0, allowed=[0, 1, 2, 3])
val_data = build(100, seed=1, allowed=[4])
vocab = build_vocab(train_data + val_data)

Xtr = torch.tensor([encode(t, vocab, MAX_LEN) for t, _ in train_data])
Ytr = torch.tensor([l for _, l in train_data])
Xva = torch.tensor([encode(t, vocab, MAX_LEN) for t, _ in val_data])
Yva = torch.tensor([l for _, l in val_data])
Xtr, Ytr, Xva, Yva = Xtr.to(device), Ytr.to(device), Xva.to(device), Yva.to(device)

model = EncoderClassifier(len(vocab), 3, max_len=MAX_LEN).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

BATCH, EPOCHS = 32, 5
tr_losses, va_losses = [], []
for epoch in range(EPOCHS):
    model.train()
    perm = torch.randperm(len(Xtr), device=device)
    total = 0.0
    for i in range(0, len(Xtr), BATCH):
        idx = perm[i:i + BATCH]
        logits = model(Xtr[idx])
        loss = loss_fn(logits, Ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    tr_losses.append(total / len(Xtr))

    model.eval()
    with torch.no_grad():
        logits = model(Xva)
        va_loss = loss_fn(logits, Yva).item()
        acc = (logits.argmax(-1) == Yva).float().mean().item()
    va_losses.append(va_loss)
    print(f"epoch {epoch+1:2d}  train {tr_losses[-1]:.4f}  val {va_loss:.4f}  acc {acc:.3f}")

plt.plot(tr_losses, label="train")
plt.plot(va_losses, label="val")
plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend()
plt.title("Encoder classifier loss")
plt.savefig("figures/phase1_encoder_loss.png", dpi=150)

# 3 sanity checks
tests = ["what is the product of 6 and 7", "write a function to sort a list", "if every cat is an animal is a cat an animal"]
model.eval()
for t in tests:
    ids = torch.tensor([encode(t, vocab, MAX_LEN)], device=device)
    print(t, "->", LABELS[model(ids).argmax(-1).item()])
