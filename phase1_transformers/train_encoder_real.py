import sys, json, re, argparse, random
sys.path.insert(0, ".")
from collections import Counter
import torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.utils import set_seed
from common.attention import EncoderClassifier

LABELS = ["math", "code", "logic"]
BIN_NAMES = ["short", "medium", "long"]
MAX_LEN = 192

ap = argparse.ArgumentParser()
ap.add_argument("--design", required=True)
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--gate", default="none")
ap.add_argument("--perturb", default="none", choices=["none", "shuffle", "nolead"])
args = ap.parse_args()
TAG = "" if args.perturb == "none" else "_" + args.perturb
RUN = f"{args.design}{TAG}_seed{args.seed}"

set_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"

def load(p):
    return [json.loads(l) for l in open(p)]

def tok(t):
    return re.findall(r"\w+|[^\w\s]", t.lower())

def wbin(t):
    n = len(t.split())
    return 0 if n < 20 else (1 if n < 45 else 2)

train = load(f"data/design_{args.design}_train.jsonl")
val = load(f"data/design_{args.design}_val.jsonl")

def perturb(t, i):
    w = t.split()
    if args.perturb == "shuffle":      # destroy word order, keep the words
        random.Random(i).shuffle(w)
        return " ".join(w)
    if args.perturb == "nolead":       # drop the first 3 words ("Write a function ...")
        return " ".join(w[3:])
    return t

val = [dict(r, text=perturb(r["text"], i)) for i, r in enumerate(val)]

cnt = Counter(w for r in train for w in tok(r["text"]))
itos = ["<pad>", "<unk>"] + [w for w, c in cnt.items() if c >= 2]
stoi = {w: i for i, w in enumerate(itos)}

def enc(t):
    ids = [stoi.get(w, 1) for w in tok(t)][:MAX_LEN]
    return ids + [0] * (MAX_LEN - len(ids))

Xtr = torch.tensor([enc(r["text"]) for r in train]).to(device)
Ytr = torch.tensor([r["label"] for r in train]).to(device)
Xva = torch.tensor([enc(r["text"]) for r in val]).to(device)
Yva = torch.tensor([r["label"] for r in val]).to(device)

val_tokens = [w for r in val for w in tok(r["text"])]
unk_rate = sum(w not in stoi for w in val_tokens) / len(val_tokens)
print(f"design {args.design}: train {len(train)}  val {len(val)}  vocab {len(itos)}  "
      f"val unk-rate {unk_rate:.3f}  seed {args.seed}  gate {args.gate}")

model = EncoderClassifier(len(itos), 3, max_len=MAX_LEN, gate_type=args.gate).to(device)
print("params:", sum(p.numel() for p in model.parameters()))
opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
loss_fn = nn.CrossEntropyLoss()

def evaluate():
    model.eval()
    with torch.no_grad():
        logits = model(Xva)
        return loss_fn(logits, Yva).item(), logits.argmax(-1).cpu().tolist()

BATCH = 32
tr_l, va_l = [], []
for ep in range(args.epochs):
    model.train()
    perm = torch.randperm(len(Xtr), device=device)
    tot = 0.0
    for i in range(0, len(Xtr), BATCH):
        idx = perm[i:i + BATCH]
        loss = loss_fn(model(Xtr[idx]), Ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item() * len(idx)
    vl, pred = evaluate()
    gold = Yva.cpu().tolist()
    acc = sum(p == g for p, g in zip(pred, gold)) / len(gold)
    tr_l.append(tot / len(Xtr))
    va_l.append(vl)
    print(f"epoch {ep+1:2d}  train {tr_l[-1]:.4f}  val {vl:.4f}  acc {acc:.3f}")

# Final-epoch report (no best-epoch picking on the validation set)
gold = Yva.cpu().tolist()
bins = [wbin(r["text"]) for r in val]
print(f"\nFINAL accuracy: {acc:.3f}")
print("per-class recall:")
for c in range(3):
    idx = [i for i, g in enumerate(gold) if g == c]
    print(f"  {LABELS[c]:5s} {sum(pred[i] == c for i in idx) / len(idx):.3f}  (n={len(idx)})")
print("recall by class x length bin (n in brackets):")
print("        " + "".join(f"{b:>14s}" for b in BIN_NAMES))
for c in range(3):
    row = f"  {LABELS[c]:5s} "
    for b in range(3):
        idx = [i for i in range(len(gold)) if gold[i] == c and bins[i] == b]
        row += f"{(sum(pred[i] == c for i in idx) / len(idx)):9.3f}[{len(idx):3d}]" if idx else f"{'-':>14s}"
    print(row)
conf = [[0] * 3 for _ in range(3)]
for g, p in zip(gold, pred):
    conf[g][p] += 1
print("confusion (rows = true, cols = predicted: math code logic):")
for c in range(3):
    print(f"  {LABELS[c]:5s} {conf[c]}")

plt.figure()
plt.plot(tr_l, label="train")
plt.plot(va_l, label="val")
plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend()
plt.title(f"Encoder, design {args.design.upper()}, seed {args.seed}")
plt.savefig(f"figures/enc_real_{RUN}.png", dpi=150)
json.dump({"design": args.design, "seed": args.seed, "acc": acc, "conf": conf,
           "train_loss": tr_l, "val_loss": va_l, "unk_rate": unk_rate, "pred": pred, "gold": gold},
          open(f"results/enc_real_{RUN}.json", "w"))
torch.save({"model": model.state_dict(), "itos": itos, "gate": args.gate, "max_len": MAX_LEN}, f"results/enc_real_{RUN}.pt")
