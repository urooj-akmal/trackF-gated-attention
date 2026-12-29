import sys, re, json, math, os
sys.path.insert(0, ".")
from collections import Counter
import torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.utils import set_seed
from common.attention import DecoderLM
from phase1_transformers.data_decoder import tok, load_texts

set_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LEN, BATCH, EPOCHS = 256, 32, 10

def keep_short(texts):                      # leave room for <eos>
    return [t for t in (tok(x) for x in texts) if len(t) < MAX_LEN]

train = keep_short(load_texts("train"))
val = keep_short(load_texts("test"))
cnt = Counter(w for t in train for w in t)  # vocabulary from training data only
itos = ["<pad>", "<unk>", "<eos>"] + [w for w, c in cnt.items() if c >= 2]
stoi = {w: i for i, w in enumerate(itos)}

def tensorize(data):                        # MAX_LEN+1 so inputs and targets are both MAX_LEN
    X = torch.zeros(len(data), MAX_LEN + 1, dtype=torch.long)
    for i, t in enumerate(data):
        ids = [stoi.get(w, 1) for w in t] + [2]
        X[i, :len(ids)] = torch.tensor(ids)
    return X

Xtr, Xva = tensorize(train), tensorize(val)
model = DecoderLM(len(itos), max_len=MAX_LEN).to(device)
print(f"train {len(train)}  val {len(val)}  vocab {len(itos)}  "
      f"params {sum(p.numel() for p in model.parameters())}")
opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
loss_fn = nn.CrossEntropyLoss(ignore_index=0, reduction="sum")

def run(X, training):
    model.train(training)
    order = torch.randperm(len(X)) if training else torch.arange(len(X))
    total, n = 0.0, 0
    for i in range(0, len(X), BATCH):
        b = X[order[i:i + BATCH]].to(device)
        inp, tgt = b[:, :-1], b[:, 1:]      # predict the NEXT token
        with torch.set_grad_enabled(training):
            logits = model(inp)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
        count = (tgt != 0).sum().item()
        if training:
            opt.zero_grad()
            (loss / count).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        total += loss.item()
        n += count
    return total / n

tr_l, va_l = [], []
for ep in range(EPOCHS):
    tr_l.append(run(Xtr, True))
    va_l.append(run(Xva, False))
    print(f"epoch {ep+1:2d}  train {tr_l[-1]:.4f}  val {va_l[-1]:.4f}  "
          f"val perplexity {math.exp(va_l[-1]):.2f}")

for d in ["figures", "results", "checkpoints"]:
    os.makedirs(d, exist_ok=True)
plt.plot(tr_l, label="train"); plt.plot(va_l, label="val")
plt.xlabel("epoch"); plt.ylabel("loss per token"); plt.legend()
plt.title("Decoder loss (GSM8K)")
plt.savefig("figures/phase1_decoder_loss.png", dpi=150)
torch.save({"model": model.state_dict(), "itos": itos}, "checkpoints/decoder.pt")
json.dump({"train_loss": tr_l, "val_loss": va_l}, open("results/decoder.json", "w"))

@torch.no_grad()
def generate(prompt, n=80):
    model.eval()
    ids = [stoi.get(w, 1) for w in tok(prompt)]
    start = len(ids)
    for _ in range(n):
        if len(ids) >= MAX_LEN:
            break
        nxt = model(torch.tensor([ids], device=device))[0, -1, 2:].argmax().item() + 2
        if nxt == 2:
            break
        ids.append(nxt)
    text = " ".join(itos[i] for i in ids[start:])
    return re.sub(r"(?<=\d) (?=\d)", "", text)

for q in ["Tom has 5 apples and buys 3 more. How many apples does he have?",
          "A book costs 12 dollars. How much do 4 books cost?",
          "Sara read 20 pages on Monday and twice as many on Tuesday. How many pages in total?"]:
    print("\nQ:", q)
    print("A:", generate("question: " + q + "\nanswer:"))
